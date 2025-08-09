"use client";
import React, { useEffect, useMemo, useRef, useState } from "react";
import JSZip from "jszip";

// We'll load transformers.js dynamically on client to avoid SSR bundling issues
let pipeline: any;
let env: any;
type PretrainedOptions = any;
async function ensureTransformersLoaded() {
  if (!pipeline || !env) {
    const mod = await import("@huggingface/transformers");
    pipeline = mod.pipeline;
    env = mod.env as any;
    // Enable local models & set backend prefs once loaded
    try {
      env.allowLocalModels = true;
      if (env?.backends?.onnx?.wasm) {
        env.backends.onnx.wasm.numThreads = 1;
      }
    } catch {
      // ignore optional tuning errors
    }
  }
}

export default function UpscaleClient() {
  const [inputURL, setInputURL] = useState<string | null>(null);
  const [resultURL, setResultURL] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const modelRef = useRef<any>(null);
  const [modelLabel, setModelLabel] = useState<string>("Xenova/stable-diffusion-x4-upscaler");
  const [localFiles, setLocalFiles] = useState<Record<string, string>>({}); // path -> blob url
  const [dtype, setDtype] = useState<"q8" | "fp32" | "fp16">("q8");
  const [downloadProgress, setDownloadProgress] = useState<string | null>(null);
  const [loadedModel, setLoadedModel] = useState<string | null>(null);
  const [useWebGPU, setUseWebGPU] = useState<boolean>(false);
  const [useQuantized, setUseQuantized] = useState<boolean>(true);
  const [localModelList, setLocalModelList] = useState<Array<{ repoId: string; savedTo: string; ready: boolean; hasQuantized: boolean }>>([]);

  function describeError(e: unknown): string {
    try {
      if (typeof e === "number") {
        return `Kód chyby: ${e} (0x${e.toString(16)}). Často souvisí s ONNX/WASM pamětí. Zkuste menší obrázek nebo jiné dtype.`;
      }
      if (typeof e === "string") return e;
      if (e && typeof e === "object") {
        // @ts-ignore
        const msg = e.message || e.toString?.();
        return String(msg ?? e);
      }
      return String(e);
    } catch {
      return "Neznámá chyba";
    }
  }

  function unloadModel() {
    try {
      console.info("Unloading model");
      modelRef.current = null;
      setLoadedModel(null);
      // Revoke any created blob URLs
      Object.values(localFiles).forEach((u) => URL.revokeObjectURL(u));
      setLocalFiles({});
    } catch {}
  }

  // create a local fetch proxy for `local://` scheme so transformers can resolve files from uploaded ZIP
  useEffect(() => {
    if (typeof window === "undefined") return;
    const originalFetch = window.fetch;
    async function proxyFetch(input: RequestInfo | URL, init?: RequestInit) {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      if (url.startsWith("local://")) {
        const mapped = localFiles[url];
        if (!mapped) return new Response("Not found", { status: 404 });
        return originalFetch(mapped, init);
      }
      return originalFetch(input as any, init);
    }
    (window as any).__originalFetch = originalFetch;
    window.fetch = proxyFetch as any;
    return () => {
      if ((window as any).__originalFetch) {
        window.fetch = (window as any).__originalFetch;
        delete (window as any).__originalFetch;
      }
    };
  }, [localFiles]);

  // Load local model list on mount
  useEffect(() => {
    (async () => {
      try {
        const res = await fetch('/api/models/list');
        const data = await res.json();
        if (res.ok && data?.items) setLocalModelList(data.items);
      } catch {}
    })();
  }, []);

  async function loadLocalFolder(fileList: FileList) {
    setError(null);
    setBusy(true);
    try {
      await ensureTransformersLoaded();
      const mapping: Record<string, string> = {};
      const files: File[] = Array.from(fileList);
      for (const f of files) {
        // Some browsers provide webkitRelativePath for directory uploads
        const rel = (f as any).webkitRelativePath || f.name;
        const norm = rel.replace(/^\/?/, "");
        const url = URL.createObjectURL(f);
        mapping[`local://${norm}`] = url;
      }
      setLocalFiles(mapping);
      // Compute common root prefix
      const keys = Object.keys(mapping);
      const parts = keys.map((k) => k.split("/").slice(0, -1));
      let prefix: string[] = [];
      if (parts.length) {
        prefix = parts.reduce((acc, arr) => {
          const len = Math.min(acc.length, arr.length);
          const out: string[] = [];
          for (let i = 0; i < len; i++) {
            if (acc[i] === arr[i]) out.push(acc[i]);
            else break;
          }
          return out;
        }, parts[0]);
      }
      const root = prefix.length ? prefix.join("/") : "local://";
      const device = useWebGPU ? "webgpu" : "wasm";
      console.info("Initializing pipeline from local folder", { root, dtype, device, quantized: useQuantized });
      modelRef.current = await pipeline(
        "image-to-image",
        root,
        { dtype, device, quantized: useQuantized } as any
      );
      setModelLabel("Lokální složka");
      setLoadedModel("Lokální složka");
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setBusy(false);
    }
  }

  const handleImage = (file: File | null) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setInputURL(url);
  };

  async function loadHuggingFaceModel(hfId: string) {
    setError(null);
    setBusy(true);
    try {
      await ensureTransformersLoaded();
      const device = useWebGPU ? "webgpu" : "wasm";
      const opts: Partial<PretrainedOptions> = { dtype, device, quantized: useQuantized } as any;
      console.info("Initializing pipeline from HF", { hfId, opts });
      modelRef.current = await pipeline("image-to-image", hfId, opts as any);
      setLoadedModel(hfId);
    } catch (e: any) {
      console.error("Model load error (HF)", e);
      setError(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  async function loadLocalModel(file: File) {
    setError(null);
    setBusy(true);
    try {
      await ensureTransformersLoaded();
      const lower = file.name.toLowerCase();
      if (lower.endsWith(".onnx")) {
        throw new Error(
          "Prosím nahrajte ZIP s celým obsahem modelu (config.json, preprocessor_config.json, model.onnx, atd.). Samotný .onnx soubor nestačí."
        );
      }
      if (lower.endsWith(".zip")) {
        // Unzip and register files for local fetching
        const zip = await JSZip.loadAsync(file);
        const mapping: Record<string, string> = {};
        const entries = Object.values(zip.files).filter((f) => !f.dir);
        for (const entry of entries) {
          const arrbuf = await entry.async("arraybuffer");
          const blob = new Blob([arrbuf]);
          const url = URL.createObjectURL(blob);
          // normalize path
          const norm = entry.name.replace(/^\/?/, "");
          mapping[`local://${norm}`] = url;
        }
        setLocalFiles(mapping);

        // Tell transformers to load from local root (we'll override fetch)
        // Use the directory-like prefix of the first file as root hint
        const first = Object.keys(mapping)[0];
        const root = first ? first.split("/").slice(0, -1).join("/") : "local://";
        const device = useWebGPU ? "webgpu" : "wasm";
        console.info("Initializing pipeline from uploaded ZIP", { root, dtype });
        modelRef.current = await pipeline(
          "image-to-image",
          root || "local://",
          { dtype, device, quantized: useQuantized } as any
        );
        setModelLabel(file.name);
        setLoadedModel(file.name);
      } else {
        throw new Error("Nepodporovaný formát. Podporováno je .zip s obsahem modelu z Hugging Face.");
      }
    } catch (e: any) {
      console.error("Model load error (local)", e);
      setError(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  async function runUpscale() {
    if (!modelRef.current || !inputURL) return;
    setBusy(true);
    setError(null);
    try {
      const t0 = performance.now();
      console.info("Starting upscaling", { dtype, hasWebGPU: typeof (globalThis as any).navigator !== 'undefined' && !!(navigator as any).gpu });
      const image = await fetch(inputURL).then((r) => r.blob());
      const out = await modelRef.current(image, {
        // For SD x4 upscaler, strength close to 1 keeps content, guidance controls faithfulness
        strength: 0.95,
        guidance_scale: 3.5,
        num_inference_steps: 15,
      });
      // out is an image Blob or ImageData depending on backend
      let blob: Blob;
      if (out instanceof Blob) {
        blob = out;
      } else if (out && typeof out === "object" && "toBlob" in out && typeof (out as any).toBlob === "function") {
        blob = await new Promise<Blob>((res) => (out as any).toBlob(res));
      } else if (out && typeof out === "object" && "data" in out && "width" in out && "height" in out) {
        // ImageData
        const canvas = document.createElement("canvas");
        canvas.width = (out as any).width;
        canvas.height = (out as any).height;
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("Canvas context not available");
        const imageData = new ImageData((out as any).data, (out as any).width, (out as any).height);
        ctx.putImageData(imageData, 0, 0);
        blob = await new Promise((res) => canvas.toBlob((b)=>res(b as Blob), "image/png"));
      } else {
        // Fallback: try to serialize
        blob = new Blob([JSON.stringify(out)], { type: "application/json" });
      }
      const t1 = performance.now();
      console.info("Upscaling finished", { ms: Math.round(t1 - t0) });
      const url = URL.createObjectURL(blob);
      setResultURL(url);
    } catch (e: any) {
      console.error("Upscale error", e);
      setError(describeError(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-5xl">
      <div className="grid gap-6 md:grid-cols-3">
        <div className="md:col-span-2 rounded-xl border border-neutral-800 p-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold">Vstupní obrázek</h2>
              <p className="text-neutral-400 text-sm">Nahrajte obrázek pro upscaling</p>
            </div>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-neutral-800 px-3 py-2 text-sm hover:bg-neutral-700">
              <input type="file" accept="image/*" className="hidden" onChange={(e)=>handleImage(e.target.files?.[0] ?? null)} />
              <span>Nahrát</span>
            </label>
          </div>
          <div className="mt-4 aspect-video overflow-hidden rounded-lg bg-neutral-900 ring-1 ring-inset ring-neutral-800 flex items-center justify-center">
            {inputURL ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={inputURL} alt="input" className="max-h-full object-contain" />
            ) : (
              <span className="text-neutral-500">Žádný obrázek</span>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-neutral-800 p-4 overflow-hidden">
          <h2 className="text-lg font-semibold">Model</h2>
          {!loadedModel ? (
            <p className="text-neutral-400 text-sm">Zvolte HF model, načtěte lokální, nebo vyberte z již stažených</p>
          ) : (
            <div className="mt-1 flex items-center justify-between rounded-md bg-neutral-900 px-3 py-2 ring-1 ring-inset ring-neutral-800">
              <div className="text-sm text-neutral-300 truncate">Načtený model: <span className="font-medium text-white">{loadedModel}</span></div>
              <button onClick={unloadModel} className="ml-3 rounded-md px-2 py-1 text-sm text-neutral-400 hover:bg-neutral-800 hover:text-white">✕</button>
            </div>
          )}

          <div className="mt-3 space-y-2">
            {!loadedModel && localModelList.length > 0 && (
              <div className="rounded-md bg-neutral-900 p-3 ring-1 ring-inset ring-neutral-800 overflow-hidden">
                <div className="mb-2 text-sm font-medium text-neutral-300">Lokálně dostupné modely</div>
                <div className="grid gap-2">
                  {localModelList.map((m) => (
                    <div key={m.repoId} className="flex items-center justify-between gap-2 rounded-md bg-neutral-950 px-2 py-2 ring-1 ring-inset ring-neutral-800 overflow-hidden">
                      <div className="min-w-0 flex-1 text-sm">
                        <div className="truncate text-white">{m.repoId}</div>
                        <div className="text-xs text-neutral-400">{m.ready ? 'připraven' : 'neúplný'}{m.hasQuantized ? ' • kvantizovaný dostupný' : ''}</div>
                      </div>
                      <button
                        disabled={!m.ready || busy}
                        onClick={async ()=>{
                          try {
                            setBusy(true); setError(null); setDownloadProgress('Inicializuji pipeline…');
                            await ensureTransformersLoaded();
                            const device = useWebGPU ? 'webgpu' : 'wasm';
                            modelRef.current = await pipeline('image-to-image', m.savedTo, { dtype, device, quantized: useQuantized } as any);
                            setLoadedModel(m.repoId);
                            setDownloadProgress(null);
                          } catch (e:any) {
                            console.error('Load local listed model error', e);
                            setError(describeError(e));
                            setDownloadProgress(null);
                          } finally { setBusy(false); }
                        }}
                        className="shrink-0 rounded-md bg-neutral-800 px-3 py-1 text-sm hover:bg-neutral-700 disabled:opacity-50"
                      >Načíst</button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {!loadedModel && (
              <>
                <input
                  type="text"
                  className="w-full rounded-md bg-neutral-900 px-3 py-2 text-sm ring-1 ring-inset ring-neutral-800 focus:outline-none focus:ring-neutral-600"
                  placeholder="např. Xenova/stable-diffusion-x4-upscaler"
                  value={modelLabel}
                  onChange={(e)=>setModelLabel(e.target.value)}
                />
                <button
                  onClick={()=>loadHuggingFaceModel(modelLabel)}
                  disabled={busy}
                  className="w-full rounded-md bg-indigo-600 px-3 py-2 text-sm font-medium hover:bg-indigo-500 disabled:opacity-50"
                >Načíst z HuggingFace</button>
                <div className="flex flex-wrap items-center gap-2 text-sm">
                  <label className="text-neutral-400">dtype:</label>
                  <select
                    className="rounded-md bg-neutral-900 px-2 py-1 ring-1 ring-inset ring-neutral-800 focus:outline-none focus:ring-neutral-600"
                    value={dtype}
                    onChange={(e)=> setDtype(e.target.value as any)}
                  >
                    <option value="q8">q8 (kvantizované)</option>
                    <option value="fp32">fp32 (vyšší přesnost)</option>
                    <option value="fp16">fp16 (WebGPU)</option>
                  </select>
                  <label className="ml-2 inline-flex items-center gap-1">
                    <input
                      type="checkbox"
                      checked={useWebGPU}
                      onChange={(e)=> setUseWebGPU(e.target.checked)}
                      className="h-4 w-4 accent-indigo-600"
                    />
                    <span className="text-neutral-400">WebGPU</span>
                  </label>
                  <label className="ml-2 inline-flex items-center gap-1">
                    <input
                      type="checkbox"
                      checked={useQuantized}
                      onChange={(e)=> setUseQuantized(e.target.checked)}
                      className="h-4 w-4 accent-indigo-600"
                    />
                    <span className="text-neutral-400">Kvantizovaný model</span>
                  </label>
                </div>
                <button
                  onClick={async ()=>{
                try {
                  setBusy(true); setError(null); setDownloadProgress("Kontroluji cache…");
                  const check = await fetch(`/api/models/download?repoId=${encodeURIComponent(modelLabel)}`);
                  const checkData = await check.json();
                  if(!check.ok) throw new Error(checkData?.error || 'Kontrola selhala');
                  const loadFrom = checkData.savedTo as string;
                  if (!checkData.exists) {
                    setDownloadProgress("Stahuji model…");
                    const res = await fetch(`/api/models/download`,{ method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ repoId: modelLabel })});
                    const data = await res.json();
                    if(!res.ok) throw new Error(data?.error || 'Stahování selhalo');
                  } else {
                    setDownloadProgress("Model nalezen v cache. Načítám…");
                  }
                  setDownloadProgress("Inicializuji pipeline…");
                  await ensureTransformersLoaded();
                      const device = useWebGPU ? "webgpu" : "wasm";
                  modelRef.current = await pipeline(
                    "image-to-image",
                    loadFrom,
                        { dtype, device, quantized: useQuantized } as any
                  );
                      setLoadedModel(modelLabel);
                  setDownloadProgress(null);
                } catch (e:any) {
                      console.error("Local download/load error", e);
                      setError(describeError(e));
                  setDownloadProgress(null);
                } finally { setBusy(false); }
                  }}
                  disabled={busy}
                  className="w-full rounded-md bg-neutral-800 px-3 py-2 text-sm font-medium hover:bg-neutral-700 disabled:opacity-50"
                >Stáhnout lokálně a načíst</button>

                <label className="block">
                  <span className="mb-1 block text-sm text-neutral-400">Nahrát lokální ZIP (celý model)</span>
                  <input type="file" accept=".zip" onChange={(e)=>e.target.files && loadLocalModel(e.target.files[0])} className="block w-full text-sm" />
                </label>
                <label className="block mt-2">
                  <span className="mb-1 block text-sm text-neutral-400">Nebo vybrat lokální složku modelu</span>
                  <input
                    type="file"
                    // @ts-ignore non-standard attribute for directory selection
                    webkitdirectory=""
                    // @ts-ignore non-standard attribute for directory selection
                    directory=""
                    onChange={(e)=> e.target.files && loadLocalFolder(e.target.files)}
                    className="block w-full text-sm"
                  />
                </label>
              </>
            )}
          </div>

          <div className="mt-4">
            <button
              onClick={runUpscale}
              disabled={busy || !inputURL || !modelRef.current}
              className="w-full rounded-md bg-emerald-600 px-3 py-2 text-sm font-medium hover:bg-emerald-500 disabled:opacity-50"
            >{busy ? 'Zpracovávám…' : 'Upscalovat'}</button>
            {downloadProgress && (
              <p className="mt-2 text-xs text-neutral-400">{downloadProgress}</p>
            )}
          </div>

          {error && <p className="mt-3 text-sm text-red-400">{error}</p>}
        </div>
      </div>

      <div className="mt-8 grid gap-6 md:grid-cols-2">
        <div className="rounded-xl border border-neutral-800 p-4">
          <h2 className="text-lg font-semibold">Výsledek</h2>
          <div className="mt-4 aspect-video overflow-hidden rounded-lg bg-neutral-900 ring-1 ring-inset ring-neutral-800 flex items-center justify-center">
            {resultURL ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={resultURL} alt="result" className="max-h-full object-contain" />
            ) : (
              <span className="text-neutral-500">Zatím žádný výsledek</span>
            )}
          </div>
          {resultURL && (
            <div className="mt-3 flex items-center justify-between">
              <a href={resultURL} download className="rounded-md bg-neutral-800 px-3 py-2 text-sm hover:bg-neutral-700">Stáhnout PNG</a>
              <button onClick={()=>setResultURL(null)} className="text-sm text-neutral-400 hover:text-white">Vyčistit</button>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-neutral-800 p-4">
          <h2 className="text-lg font-semibold">Tipy</h2>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-neutral-400">
            <li>WebGPU výrazně zrychlí inferenci. V Chrome zapněte "chrome://flags/#enable-unsafe-webgpu" pokud není dostupné.</li>
            <li>Modely z HuggingFace se cachují v IndexedDB.</li>
            <li>Lokální ONNX/ZIP musí být kompatibilní s pipeline "image-to-image" (např. SD x4 upscaler). ZIP může obsahovat víc souborů (model.onnx, config.json, tokenizer atd.).</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
