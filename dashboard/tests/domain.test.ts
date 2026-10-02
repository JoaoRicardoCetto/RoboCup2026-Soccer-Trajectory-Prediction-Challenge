import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  evaluate,
  GROUPS,
  OBJECTS,
  parseTracking,
  truthCoverage,
  validatePrediction,
} from "../src/domain";
import { FACTORS, parseExperiment } from "../src/experiments-domain";

const root = resolve("..");
const name = "HELIOS2024_4-vs-Mars_0.tracking.csv";
const read = (folder: string) =>
  readFileSync(resolve(root, "example", folder, name), "utf8");
const history = parseTracking(read("test-data"));
const truth = parseTracking(read("ground-truth"));
const prediction = parseTracking(read("baseline-generated"));
const synthetic = (ids: number[], change = "") =>
  [
    "#," + OBJECTS.flatMap((id) => [`${id}_x`, `${id}_y`]).join(","),
    ...ids.map((id) => `${id},${OBJECTS.flatMap(() => ["0", "0"]).join(",")}`),
  ].join("\n") + change;

describe("Contrato de tracking e avaliação", () => {
  it("preserva # como índice, mesmo quando cycle difere", () => {
    const file = readFileSync(
      resolve(
        root,
        "test-data/stp-challenge_20260604192124-HELIOS2024_2-vs-CYRUS_0.tracking.csv",
      ),
      "utf8",
    );
    const last = parseTracking(file).at(-1)!;
    expect(last.id).toBe(2798);
    expect(last.cycle).toBe(2478);
  });
  it("aceita os 30 quadros contíguos e a referência completa", () => {
    expect(() => validatePrediction(history, prediction)).not.toThrow();
    expect(truthCoverage(prediction, truth)).toBeNull();
    expect(GROUPS.defense).toEqual(["l2", "l3", "l4", "l5", "l6"]);
    expect(GROUPS.attack).toEqual(["l7", "l8", "l9", "l10", "l11"]);
  });
  it("não fabrica métricas sem referência completa", () => {
    expect(evaluate(prediction)).toBeNull();
    expect(
      evaluate(
        prediction,
        truth.filter((f) => f.id !== 267),
      ),
    ).toBeNull();
    expect(truthCoverage(prediction, truth.slice(0, 267))).toContain("17/30");
  });
  it("rejeita colunas ausentes e duplicadas", () => {
    expect(() => parseTracking("#,b_x,b_y\n1,0,0")).toThrow("Colunas ausentes");
    expect(() =>
      parseTracking(synthetic([1]).replace("b_x,b_y", "b_x,b_x")),
    ).toThrow("duplicadas");
  });
  it("rejeita ausências, NaN, infinitos, índices duplicados e fora de ordem", () => {
    for (const value of ["", "NaN", "Infinity"])
      expect(() =>
        parseTracking(synthetic([1]).replace("1,0,0", `1,${value},0`)),
      ).toThrow("inválido");
    expect(() => parseTracking(synthetic([1, 1]))).toThrow("duplicado");
    expect(() => parseTracking(synthetic([2, 1]))).toThrow("ordem");
  });
  it("rejeita horizonte e continuidade incorretos", () => {
    expect(() => validatePrediction(history, prediction.slice(1))).toThrow(
      "30 quadros",
    );
    expect(() =>
      validatePrediction(
        history,
        prediction.map((f) => ({ ...f, id: f.id + 1 })),
      ),
    ).toThrow("Continuidade");
  });
  it("coincide com o avaliador Python em até 1e-6 nos dois exemplos", () => {
    const references = JSON.parse(
      execFileSync("python", ["scripts/reference-metrics.py"], {
        encoding: "utf8",
      }),
    );
    for (const folder of ["baseline-generated", "submission"]) {
      const actual = evaluate(parseTracking(read(folder)), truth)!;
      const expected = references[folder];
      expect(Math.abs(actual.average - expected.average_error)).toBeLessThan(
        1e-6,
      );
      expect(Math.abs(actual.endpoint - expected.endpoint_error)).toBeLessThan(
        1e-6,
      );
      for (const object of actual.objects) {
        const reference = expected.object_scores.find(
          (o: { name: string }) => o.name === object.object,
        );
        expect(Math.abs(object.average - reference.average_error)).toBeLessThan(
          1e-6,
        );
        expect(
          Math.abs(object.endpoint - reference.endpoint_error),
        ).toBeLessThan(1e-6);
      }
    }
  });
  it("não inclui o time direito no score", () => {
    const changed = prediction.map((f) => ({
      ...f,
      points: { ...f.points, r1: { x: 9999, y: 9999 } },
    }));
    expect(evaluate(changed, truth)?.average).toBe(
      evaluate(prediction, truth)?.average,
    );
  });
});

describe("Importação de DoE", () => {
  const header = [
    "configuration_id",
    ...FACTORS,
    "seed",
    "validation_error",
    "status",
  ].join(",");
  const row = (seed: number, error: number, status = "completed") =>
    ["config-1", ...FACTORS.map(() => 1), seed, error, status].join(",");
  it("agrega apenas concluídos e calcula o desvio amostral", () => {
    const data = parseExperiment(
      [header, row(1, 2), row(2, 4), row(3, 100, "failed")].join("\n"),
    );
    expect(data.skipped).toBe(1);
    expect(data.configurations[0].mean).toBe(3);
    expect(data.configurations[0].std).toBeCloseTo(Math.sqrt(2));
  });
  it("uma seed não inventa desvio e duplicatas são recusadas", () => {
    expect(
      parseExperiment([header, row(1, 2)].join("\n")).configurations[0].std,
    ).toBeNull();
    expect(() =>
      parseExperiment([header, row(1, 2), row(1, 4)].join("\n")),
    ).toThrow("seed duplicada");
  });
  it("lê summary e exige consistência dos números", () => {
    const summaryHeader = [
      "configuration_id",
      ...FACTORS,
      "seed_count",
      "mean_validation_error",
      "std_validation_error",
    ].join(",");
    const values = ["a", ...FACTORS.map(() => 1), 3, 2.5, 0.1].join(",");
    expect(
      parseExperiment(`${summaryHeader}\n${values}`).configurations[0].count,
    ).toBe(3);
    expect(() =>
      parseExperiment(`${summaryHeader}\n${values}\n${values}`),
    ).toThrow("duplicada");
    expect(() =>
      parseExperiment(`${summaryHeader}\n${values.replace("2.5", "NaN")}`),
    ).toThrow("inválido");
  });
});
