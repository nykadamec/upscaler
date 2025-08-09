import { NextRequest, NextResponse } from "next/server";
import { readdir, stat, access } from "fs/promises";
import path from "path";

async function fileExists(p: string) {
  try {
    await access(p);
    return true;
  } catch {
    return false;
  }
}

export async function GET(_req: NextRequest) {
  try {
    const modelsRoot = path.join(process.cwd(), "public", "models");
    let orgs: string[] = [];
    try {
      orgs = await readdir(modelsRoot);
    } catch {
      return NextResponse.json({ ok: true, items: [] });
    }

    const items: Array<{
      repoId: string;
      savedTo: string;
      files: string[];
      ready: boolean;
      hasQuantized: boolean;
    }> = [];

    for (const org of orgs) {
      const orgPath = path.join(modelsRoot, org);
      const st = await stat(orgPath).catch(() => null);
      if (!st || !st.isDirectory()) continue;
      const repos = await readdir(orgPath).catch(() => []);
      for (const name of repos) {
        const repoPath = path.join(orgPath, name);
        const st2 = await stat(repoPath).catch(() => null);
        if (!st2 || !st2.isDirectory()) continue;
        const candidates = [
          "config.json",
          "preprocessor_config.json",
          "model.onnx",
          "model_quantized.onnx",
          path.join("onnx", "model.onnx"),
          path.join("onnx", "model_quantized.onnx"),
        ];
        const existing: string[] = [];
        for (const rel of candidates) {
          const p = path.join(repoPath, rel);
          if (await fileExists(p)) existing.push(rel);
        }
        const hasConfig = existing.includes("config.json");
        const hasModel = existing.some((f) => /(^|\/)model(_quantized)?\.onnx$/.test(f));
        const hasQuantized = existing.some((f) => /(^|\/)model_quantized\.onnx$/.test(f));
        items.push({
          repoId: `${org}/${name}`,
          savedTo: `/models/${org}/${name}`,
          files: existing,
          ready: hasConfig && hasModel,
          hasQuantized,
        });
      }
    }

    return NextResponse.json({ ok: true, items });
  } catch (e: any) {
    return NextResponse.json({ error: e?.message ?? String(e) }, { status: 500 });
  }
}


