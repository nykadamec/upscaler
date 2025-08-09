import UpscaleClient from "@/components/UpscaleClient";

export default function Home() {
  return (
    <div className="min-h-screen bg-neutral-950 text-white">
      <main className="container mx-auto px-4 py-12">
        <section className="mx-auto max-w-5xl text-center">
          <h1 className="text-4xl md:text-6xl font-semibold tracking-tight">Upscaler</h1>
          <p className="mt-4 text-neutral-400">Upscalujte obrázky v prohlížeči pomocí Transformers.js a ONNX.</p>
        </section>

        <section className="mt-10">
          <UpscaleClient />
        </section>
      </main>
      <footer className="border-t border-neutral-800 py-8 text-center text-neutral-500">
        <p>
          UI inspirováno moderními layouty z Dribbble. Postaveno s Next.js a Tailwind CSS.
        </p>
      </footer>
    </div>
  );
}
