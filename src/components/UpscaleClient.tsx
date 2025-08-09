"use client";
import React, { useMemo, useRef, useState } from "react";
import { env, pipeline, PretrainedOptions } from "@xenova/transformers";

// Enable local model usage if user selects a local ONNX
env.allowLocalModels = true;
// Prefer WebGPU when available, fallback to WASM
env.backends.onnx.wasm.numThreads = 1;

export default function UpscaleClient() {
  const [inputURL, setInputURL] = useState<string | null>(null);
  const [resultURL, setResultURL] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const modelRef = useRef<any>(null);
  const [modelLabel, setModelLabel] = useState<string>("Xenova/stable-diffusion-x4-upscaler");

  const handleImage = (file: File | null) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setInputURL(url);
  };

  async function loadHuggingFaceModel(hfId: string) {
    setError(null);
    setBusy(true);
    try {
      const opts: Partial<PretrainedOptions> = { quantized: true };
      modelRef.current = await pipeline("image-to-image", hfId, opts as any);
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setBusy(false);
    }
  }

  async function loadLocalModel(file: File) {
    setError(null);
    setBusy(true);
    try {
      const buf = await file.arrayBuffer();
      // @ts-ignore: transformers.js accepts ArrayBuffer for local
      modelRef.current = await pipeline("image-to-image", buf, { quantized: true } as any);
      setModelLabel(file.name);
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setBusy(false);
    }
  }

  async function runUpscale() {
    if (!modelRef.current || !inputURL) return;
    setBusy(true);
    setError(null);
    try {
      const image = await fetch(inputURL).then((r) => r.blob());
      const out = await modelRef.current(image, {
        // For SD x4 upscaler, strength close to 1 keeps content, guidance controls faithfulness
        strength: 0.99,
        guidance_scale: 3.0,
        num_inference_steps: 20,
      });
      // out is an image Blob or ImageData depending on backend
      let blob: Blob;
      if (out instanceof Blob) blob = out;
      else if (out?.toBlob) blob = await new Promise<Blob>((res) => out.toBlob(res));
      else blob = new Blob([out], { type: "image/png" });
      const url = URL.createObjectURL(blob);
      setResultURL(url);
    } catch (e: any) {
      setError(e?.message ?? String(e));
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

        <div className="rounded-xl border border-neutral-800 p-4">
          <h2 className="text-lg font-semibold">Model</h2>
          <p className="text-neutral-400 text-sm">Zvolte HF model nebo nahrajte vlastní ONNX</p>

          <div className="mt-3 space-y-2">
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

            <label className="block">
              <span className="mb-1 block text-sm text-neutral-400">Nahrát lokální ONNX</span>
              <input type="file" accept=".onnx" onChange={(e)=>e.target.files && loadLocalModel(e.target.files[0])} className="block w-full text-sm" />
            </label>
          </div>

          <div className="mt-4">
            <button
              onClick={runUpscale}
              disabled={busy || !inputURL || !modelRef.current}
              className="w-full rounded-md bg-emerald-600 px-3 py-2 text-sm font-medium hover:bg-emerald-500 disabled:opacity-50"
            >{busy ? 'Zpracovávám…' : 'Upscalovat'}</button>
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
            <li>Lokální ONNX musí být kompatibilní s pipeline "image-to-image" (např. SD x4 upscaler).</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
