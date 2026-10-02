import { csvRows, numberValue } from "./domain";

export const FACTORS = [
  "history_frames",
  "hidden_size",
  "num_layers",
  "dropout",
  "residual_scale",
  "batch_size",
  "learning_rate",
  "weight_decay",
  "endpoint_weight",
  "mse_weight",
];
export interface Configuration {
  id: string;
  mean: number;
  std: number | null;
  count: number;
  factors: Record<string, number>;
}
export interface Experiment {
  id: string;
  name: string;
  protocol: string;
  source: string;
  configurations: Configuration[];
  skipped: number;
}
export function parseExperiment(
  text: string,
): Pick<Experiment, "configurations" | "skipped"> {
  const { rows, fields } = csvRows(text);
  const summary = fields.includes("mean_validation_error");
  const required = [
    "configuration_id",
    ...FACTORS,
    ...(summary
      ? ["mean_validation_error", "std_validation_error", "seed_count"]
      : ["validation_error", "seed"]),
  ];
  const missing = required.filter((x) => !fields.includes(x));
  if (missing.length)
    throw new Error(`Colunas ausentes no experimento: ${missing.join(", ")}.`);
  const buckets = new Map<
    string,
    { errors: number[]; seeds: Set<number>; factors: Record<string, number> }
  >();
  const configurations: Configuration[] = [];
  let skipped = 0;
  const seen = new Set<string>();
  for (const row of rows) {
    if (!summary && row.status && row.status !== "completed") {
      skipped++;
      continue;
    }
    const id = row.configuration_id?.trim();
    if (!id) throw new Error("configuration_id ausente.");
    const factors = Object.fromEntries(
      FACTORS.map((f) => [f, numberValue(row[f], `${id}: ${f}`)]),
    );
    const error = numberValue(
      row[summary ? "mean_validation_error" : "validation_error"],
      `${id}: erro`,
    );
    if (error < 0) throw new Error(`${id}: erro negativo.`);
    if (summary) {
      if (seen.has(id)) throw new Error(`Configuração duplicada: ${id}.`);
      seen.add(id);
      const count = numberValue(row.seed_count, `${id}: seed_count`);
      if (!Number.isInteger(count) || count < 1)
        throw new Error(`${id}: seed_count inválido.`);
      const std = row.std_validation_error?.trim()
        ? numberValue(row.std_validation_error, `${id}: desvio`)
        : null;
      if ((count > 1 && std === null) || (std !== null && std < 0))
        throw new Error(`${id}: desvio padrão inválido.`);
      configurations.push({ id, mean: error, std, count, factors });
    } else {
      const seed = numberValue(row.seed, `${id}: seed`);
      const bucket = buckets.get(id) ?? {
        errors: [],
        seeds: new Set<number>(),
        factors,
      };
      if (bucket.seeds.has(seed))
        throw new Error(`${id}: seed duplicada ${seed}.`);
      if (FACTORS.some((f) => bucket.factors[f] !== factors[f]))
        throw new Error(`${id}: hiperparâmetros inconsistentes.`);
      bucket.errors.push(error);
      bucket.seeds.add(seed);
      buckets.set(id, bucket);
    }
  }
  for (const [id, bucket] of buckets) {
    const count = bucket.errors.length;
    const mean = bucket.errors.reduce((a, b) => a + b, 0) / count;
    const std =
      count > 1
        ? Math.sqrt(
            bucket.errors.reduce((a, b) => a + (b - mean) ** 2, 0) /
              (count - 1),
          )
        : null;
    configurations.push({ id, mean, std, count, factors: bucket.factors });
  }
  if (!configurations.length)
    throw new Error("Nenhuma execução concluída com resultado válido.");
  return {
    configurations: configurations.sort(
      (a, b) => a.mean - b.mean || a.id.localeCompare(b.id),
    ),
    skipped,
  };
}
