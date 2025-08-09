import { NextRequest, NextResponse } from "next/server";
import { mkdir, writeFile, access } from "fs/promises";
import path from "path";

type DownloadBody = {
  repoId: string; // e.g. "Xenova/stable-diffusion-x4-upscaler"
  files?: string[]; // optional override list
  revision?: string; // default: main
};

function sanitizeRepoId(repoId: string): { org: string; name: string } {
  const parts = repoId.split("/").filter(Boolean);
  if (parts.length !== 2) throw new Error("repoId musí být ve tvaru org/name");
  const [org, name] = parts;
  if (org.includes("..") || name.includes("..")) throw new Error("Neplatný repoId");
  return { org, name };
}

async function fileExists(p: string) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as DownloadBody;
    if (!body?.repoId) return NextResponse.json({ error: "repoId je povinné" }, { status: 400 });
    const { org, name } = sanitizeRepoId(body.repoId);
    const revision = body.revision || "main";

    const defaultFiles = [
      "config.json",
      "preprocessor_config.json",
      "model.onnx",
      "model_quantized.onnx",
      "onnx/model.onnx",
      "onnx/model_quantized.onnx",
    ];
    const files = body.files && body.files.length ? body.files : defaultFiles;

    const publicRoot = path.join(process.cwd(), "public", "models", org, name);
    await mkdir(publicRoot, { recursive: true });

    const downloaded: string[] = [];
    for (const rel of files) {
      const targetPath = path.join(publicRoot, rel);
      const targetDir = path.dirname(targetPath);
      await mkdir(targetDir, { recursive: true });
      // Skip if already exists
      if (await fileExists(targetPath)) {
        downloaded.push(rel + " (cached)");
        continue;
      }
      const url = `https://huggingface.co/${org}/${name}/resolve/${revision}/${rel}`;
      const res = await fetch(url);
      if (!res.ok) {
        continue; // optional file, skip silently
      }
      const buf = Buffer.from(await res.arrayBuffer());
      await writeFile(targetPath, buf);
      downloaded.push(rel);
    }

    return NextResponse.json({
      ok: true,
      savedTo: `/models/${org}/${name}`,
      files: downloaded,
    });
  } catch (e: any) {
    return NextResponse.json({ error: e?.message ?? String(e) }, { status: 500 });
  }
}

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = new URL(req.url);
    const repoId = searchParams.get("repoId") || "";
    if (!repoId) return NextResponse.json({ error: "repoId je povinné" }, { status: 400 });
    const { org, name } = sanitizeRepoId(repoId);

    const defaultFiles = [
      "config.json",
      "preprocessor_config.json",
      "model.onnx",
      "model_quantized.onnx",
      "onnx/model.onnx",
      "onnx/model_quantized.onnx",
    ];
    const publicRoot = path.join(process.cwd(), "public", "models", org, name);

    const existing: string[] = [];
    for (const rel of defaultFiles) {
      const p = path.join(publicRoot, rel);
      if (await fileExists(p)) existing.push(rel);
    }

    const hasConfig = existing.includes("config.json");
    const hasModel = existing.some((f) => /(^|\/)model(_quantized)?\.onnx$/.test(f));
    const exists = hasConfig && hasModel;
    return NextResponse.json({
      ok: true,
      exists,
      savedTo: `/models/${org}/${name}`,
      existing,
      missing: defaultFiles.filter((f) => !existing.includes(f)),
    });
  } catch (e: any) {
    return NextResponse.json({ error: e?.message ?? String(e) }, { status: 500 });
  }
}


