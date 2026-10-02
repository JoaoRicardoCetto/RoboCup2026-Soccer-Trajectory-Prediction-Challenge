import Papa from "papaparse";

export const OBJECTS = [
  "b",
  ...Array.from({ length: 11 }, (_, i) => `l${i + 1}`),
];
export const RIGHT = Array.from({ length: 11 }, (_, i) => `r${i + 1}`);
export const GROUPS: Record<string, string[]> = {
  all: OBJECTS,
  ball: ["b"],
  keeper: ["l1"],
  defense: OBJECTS.slice(2, 7),
  attack: OBJECTS.slice(7),
};
export const GROUP_NAMES: Record<string, string> = {
  all: "Todos",
  ball: "Bola",
  keeper: "Goleiro",
  defense: "Defesa · l2–l6",
  attack: "Apoio · l7–l11",
};
export interface Point {
  x: number;
  y: number;
}
export interface Frame {
  id: number;
  cycle: number | null;
  points: Record<string, Point>;
}
export interface Asset {
  source: string;
  sha256?: string;
  url?: string;
}
export interface Prediction {
  id: string;
  name: string;
  frames: Frame[];
  asset: Asset;
  stage?: string;
}
export interface Scene {
  id: string;
  title: string;
  subtitle: string;
  history: Frame[];
  truth?: Frame[];
  historyAsset: Asset;
  truthAsset?: Asset;
  predictions: Prediction[];
  imported?: boolean;
}
export interface SceneEntry {
  id: string;
  title: string;
  subtitle: string;
  kind: string;
  history: Asset & { url: string };
  truth?: Asset & { url: string };
  predictions: {
    id: string;
    name: string;
    stage?: string;
    asset: Asset & { url: string };
  }[];
}
export interface Score {
  object: string;
  average: number;
  endpoint: number;
}
export interface Metrics {
  average: number;
  endpoint: number;
  objects: Score[];
  frames: {
    frame: number;
    id: number;
    average: number;
    ball: number;
    players: number;
  }[];
}

export function csvRows(text: string): {
  rows: Record<string, string>[];
  fields: string[];
} {
  const parsed = Papa.parse<Record<string, string>>(
    text.replace(/^\uFEFF/, ""),
    { header: true, skipEmptyLines: "greedy", comments: false },
  );
  if (parsed.errors.length)
    throw new Error(`CSV inválido: ${parsed.errors[0].message}`);
  if (Object.keys(parsed.meta.renamedHeaders ?? {}).length)
    throw new Error("O CSV contém colunas duplicadas.");
  if (!parsed.data.length) throw new Error("O arquivo está vazio.");
  return { rows: parsed.data, fields: parsed.meta.fields ?? [] };
}
export function numberValue(value: string | undefined, label: string): number {
  if (
    value === undefined ||
    value.trim() === "" ||
    !Number.isFinite(Number(value))
  )
    throw new Error(`${label}: valor numérico ausente ou inválido.`);
  return Number(value);
}
export function parseTracking(text: string): Frame[] {
  const { rows, fields } = csvRows(text);
  const required = ["#", ...OBJECTS.flatMap((id) => [`${id}_x`, `${id}_y`])];
  const missing = required.filter((key) => !fields.includes(key));
  if (missing.length)
    throw new Error(`Colunas ausentes: ${missing.join(", ")}.`);
  const ids = new Set<number>();
  let previous = -Infinity;
  return rows.map((row, index) => {
    const id = numberValue(row["#"], `Linha ${index + 2}, #`);
    if (!Number.isInteger(id)) throw new Error("O índice # deve ser inteiro.");
    if (ids.has(id)) throw new Error(`Índice # duplicado: ${id}.`);
    if (id <= previous)
      throw new Error("Os índices # devem estar em ordem crescente.");
    ids.add(id);
    previous = id;
    const points: Record<string, Point> = {};
    for (const object of [...OBJECTS, ...RIGHT]) {
      if (
        RIGHT.includes(object) &&
        (!fields.includes(`${object}_x`) || !fields.includes(`${object}_y`))
      )
        continue;
      points[object] = {
        x: numberValue(row[`${object}_x`], `#${id}, ${object}_x`),
        y: numberValue(row[`${object}_y`], `#${id}, ${object}_y`),
      };
    }
    const cycle = row.cycle?.trim()
      ? numberValue(row.cycle, `#${id}, cycle`)
      : null;
    return { id, cycle, points };
  });
}
export function validatePrediction(history: Frame[], prediction: Frame[]) {
  if (!history.length) throw new Error("O histórico está vazio.");
  if (prediction.length !== 30)
    throw new Error(
      `A previsão deve conter 30 quadros; encontrados ${prediction.length}.`,
    );
  const last = history.at(-1)!.id;
  prediction.forEach((frame, i) => {
    if (frame.id !== last + i + 1)
      throw new Error(
        `Continuidade inválida: esperado #${last + i + 1}, encontrado #${frame.id}.`,
      );
  });
}
export function truthCoverage(
  prediction: Frame[],
  truth?: Frame[],
): string | null {
  if (!truth) return "Sem trajetória real";
  const ids = new Set(truth.map((f) => f.id));
  const count = prediction.filter((f) => ids.has(f.id)).length;
  return count === 30
    ? null
    : `Trajetória real incompleta: ${count}/30 quadros`;
}
export function evaluate(
  prediction: Frame[],
  truth?: Frame[],
  objects = OBJECTS,
): Metrics | null {
  if (
    !objects.length ||
    prediction.length !== 30 ||
    truthCoverage(prediction, truth)
  )
    return null;
  const lookup = new Map(truth!.map((f) => [f.id, f]));
  const distances = prediction.map((frame) =>
    Object.fromEntries(
      OBJECTS.map((id) => {
        const actual = lookup.get(frame.id)!.points[id];
        return [
          id,
          Math.hypot(
            frame.points[id].x - actual.x,
            frame.points[id].y - actual.y,
          ),
        ];
      }),
    ),
  );
  const mean = (values: number[]) =>
    values.reduce((a, b) => a + b, 0) / values.length;
  const scores = objects.map((object) => ({
    object,
    average: mean(distances.map((d) => d[object])),
    endpoint: distances.at(-1)![object],
  }));
  return {
    average: mean(scores.map((s) => s.average)),
    endpoint: mean(scores.map((s) => s.endpoint)),
    objects: scores,
    frames: distances.map((d, i) => ({
      frame: i + 1,
      id: prediction[i].id,
      average: mean(objects.map((id) => d[id])),
      ball: d.b,
      players: mean(OBJECTS.slice(1).map((id) => d[id])),
    })),
  };
}
export const format = (value: number | null | undefined, digits = 3) =>
  value == null
    ? "—"
    : value.toLocaleString("pt-BR", {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
      });
export const objectLabel = (id: string) =>
  id === "b" ? "Bola" : `Jogador ${id}`;
export const assetUrl = (path: string) => `${import.meta.env.BASE_URL}${path}`;
export async function loadScene(
  entry: SceneEntry,
  signal?: AbortSignal,
): Promise<Scene> {
  const fetchFrames = async (asset: Asset & { url: string }) => {
    const response = await fetch(assetUrl(asset.url), { signal });
    if (!response.ok)
      throw new Error(`Não foi possível carregar ${asset.source}.`);
    return parseTracking(await response.text());
  };
  const [history, truth, predictions] = await Promise.all([
    fetchFrames(entry.history),
    entry.truth ? fetchFrames(entry.truth) : undefined,
    Promise.all(
      entry.predictions.map(async (p) => ({
        ...p,
        frames: await fetchFrames(p.asset),
      })),
    ),
  ]);
  predictions.forEach((p) => validatePrediction(history, p.frames));
  return {
    id: entry.id,
    title: entry.title,
    subtitle: entry.subtitle,
    history,
    truth,
    predictions,
    historyAsset: entry.history,
    truthAsset: entry.truth,
  };
}
