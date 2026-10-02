import { mkdir, readFile, writeFile, readdir } from "node:fs/promises";
import { createHash } from "node:crypto";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const dashboard = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const root = resolve(dashboard, "..");
async function asset(source, destination) {
  const bytes = await readFile(resolve(root, source));
  const output = resolve(dashboard, "public", destination);
  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, bytes);
  return {
    url: destination,
    source,
    sha256: createHash("sha256").update(bytes).digest("hex"),
  };
}
const example = "HELIOS2024_4-vs-Mars_0.tracking.csv";
const scenes = [
  {
    id: "example",
    title: "HELIOS2024 × Mars",
    subtitle: "Exemplo com referência real",
    kind: "example",
    history: await asset(
      `example/test-data/${example}`,
      `data/example/history.csv`,
    ),
    truth: await asset(
      `example/ground-truth/${example}`,
      `data/example/truth.csv`,
    ),
    predictions: [
      {
        id: "baseline",
        name: "Baseline salva",
        stage: "physical",
        asset: await asset(
          `example/baseline-generated/${example}`,
          "data/example/baseline.csv",
        ),
      },
      {
        id: "provided",
        name: "Previsão do exemplo",
        asset: await asset(
          `example/submission/${example}`,
          "data/example/provided.csv",
        ),
      },
    ],
  },
];
for (const [i, file] of (await readdir(resolve(root, "test-data")))
  .filter((x) => x.endsWith(".tracking.csv"))
  .sort()
  .entries()) {
  const id = `challenge-${i + 1}`;
  const teams = file.match(
    /stp-challenge_\d+-(.+)_\d+-vs-(.+)_\d+\.tracking\.csv/,
  );
  scenes.push({
    id,
    title: teams ? `${teams[1]} × ${teams[2]}` : file,
    subtitle: `Cena ${i + 1} · ${file.match(/stp-challenge_(\d+)/)?.[1] ?? ""}`,
    kind: "challenge",
    history: await asset(`test-data/${file}`, `data/${id}/history.csv`),
    predictions: [
      {
        id: "saved",
        name: "Submissão salva",
        stage: "submission",
        asset: await asset(`submission/${file}`, `data/${id}/prediction.csv`),
      },
    ],
  });
}
await mkdir(resolve(dashboard, "public/data"), { recursive: true });
await writeFile(
  resolve(dashboard, "public/data/catalog.json"),
  JSON.stringify(scenes, null, 2),
);
await asset("README.md", "docs/solution.md");
await asset("DoE/documentacao_cientifica_avancos.md", "docs/research.md");
console.log(
  `Catálogo preparado: ${scenes.length} cenas. Os arquivos originais foram preservados.`,
);
