import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { OBJECTS } from "../../src/domain";
import { FACTORS } from "../../src/experiments-domain";

const csv = (start: number, length: number) =>
  [
    "#,cycle," + OBJECTS.flatMap((id) => [`${id}_x`, `${id}_y`]).join(","),
    ...Array.from(
      { length },
      (_, i) =>
        `${start + i},${start + i - 1},${OBJECTS.flatMap(() => [String(i), "0"]).join(",")}`,
    ),
  ].join("\n");
const file = (text: string, name = "scene.tracking.csv") => ({
  name,
  mimeType: "text/csv",
  buffer: Buffer.from(text),
});

test("campo, sincronização, reprodução, tela cheia e exportação", async ({
  page,
}, info) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await expect(page.getByTestId("global-average")).toContainText("4,980");
  const pixels = await page
    .locator("canvas")
    .evaluate((el: HTMLCanvasElement) => {
      const bytes = el
        .getContext("2d")!
        .getImageData(0, 0, el.width, el.height).data;
      const colors = new Set<string>();
      for (let i = 0; i < bytes.length; i += 80)
        colors.add(`${bytes[i]}:${bytes[i + 1]}:${bytes[i + 2]}`);
      return colors.size;
    });
  expect(pixels).toBeGreaterThan(30);
  await page.screenshot({
    path: info.outputPath("desktop.png"),
    fullPage: true,
  });
  await page.getByLabel("Previsão de comparação").selectOption("provided");
  await page.getByRole("button", { name: "Comparar lado a lado" }).click();
  await expect(page.locator("canvas")).toHaveCount(2);
  const before = await page
    .locator("canvas")
    .first()
    .evaluate((el: HTMLCanvasElement) => el.toDataURL());
  await page
    .getByRole("button", { name: "Próximo quadro", exact: true })
    .click();
  await expect(page.getByTestId("frame-readout")).toContainText("#252");
  await expect(page.locator("canvas").first()).toHaveAttribute(
    "aria-label",
    /quadro 252/,
  );
  await expect(page.locator("canvas").last()).toHaveAttribute(
    "aria-label",
    /quadro 252/,
  );
  const after = await page
    .locator("canvas")
    .first()
    .evaluate((el: HTMLCanvasElement) => el.toDataURL());
  expect(after).not.toBe(before);
  await page.getByRole("button", { name: "Reproduzir", exact: true }).click();
  await expect(page.getByTestId("frame-readout")).not.toContainText("#252");
  await page.getByRole("button", { name: "Pausar", exact: true }).click();
  await page.getByRole("button", { name: "Tela cheia", exact: true }).click();
  await expect
    .poll(() => page.evaluate(() => !!document.fullscreenElement))
    .toBe(true);
  await page.evaluate(() => document.exitFullscreen());
  const downloadEvent = page.waitForEvent("download");
  await page.getByRole("button", { name: "Exportar campo como PNG" }).click();
  const download = await downloadEvent;
  const path = info.outputPath("field.png");
  await download.saveAs(path);
  expect((await readFile(path)).subarray(1, 4).toString()).toBe("PNG");
  await page.getByRole("button", { name: "Goleiro", exact: true }).click();
  await expect(page.locator(".object-table tbody tr")).toHaveCount(1);
  expect(errors).toEqual([]);
});

test("cenas sem referência, origem e orientação das equipes", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByTestId("global-average")).toContainText("4,980");
  for (let i = 1; i <= 4; i++) {
    await page
      .getByLabel("Cena", { exact: true })
      .selectOption(`challenge-${i}`);
    await expect(page.getByTestId("global-average")).toContainText("—");
    await expect(
      page.getByRole("heading", { name: "Sem trajetória real", exact: true }),
    ).toBeVisible();
    await expect(page.locator("h1")).toHaveText(
      i <= 2 ? "HELIOS2024 × CYRUS" : "CYRUS × HELIOS2024",
    );
  }
});

test("importação de cena valida erros e habilita referência incompleta sem métricas", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByTestId("global-average")).toContainText("4,980");
  await page
    .getByRole("button", { name: "Importar dados", exact: true })
    .click();
  await page.getByLabel("Nome da cena", { exact: true }).fill("Cena importada");
  await page
    .getByLabel("Histórico observado (.tracking.csv)", { exact: true })
    .setInputFiles(file(csv(1, 5)));
  await page
    .getByLabel("Nome da previsão", { exact: true })
    .fill("Modelo importado");
  await page
    .getByLabel("Arquivo de previsão", { exact: true })
    .setInputFiles(file(csv(6, 29)));
  await page.getByRole("button", { name: "Importar", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("30 quadros");
  await page
    .getByLabel("Arquivo de previsão", { exact: true })
    .setInputFiles(file(csv(6, 30)));
  await page
    .getByLabel("Trajetória real (.tracking.csv, opcional)", { exact: true })
    .setInputFiles(file(csv(6, 30)));
  await page
    .getByLabel("Etapa da solução (opcional)", { exact: true })
    .selectOption("torch-mlp");
  await page.getByRole("button", { name: "Importar", exact: true }).click();
  await expect(page.locator("dialog")).toHaveCount(0);
  await expect(page.locator("h1")).toHaveText("Cena importada");
  await expect(page.getByTestId("global-average")).toContainText("0,000");
  await page
    .getByRole("button", { name: "Importar dados", exact: true })
    .click();
  await page.getByLabel("Destino", { exact: true }).selectOption("current");
  await page
    .getByLabel("Trajetória real (.tracking.csv, opcional)", { exact: true })
    .setInputFiles(file(csv(6, 29)));
  await page.getByRole("button", { name: "Importar", exact: true }).click();
  await expect(page.getByTestId("global-average")).toContainText("—");
  await expect(
    page.getByRole("heading", {
      name: "Trajetória real incompleta: 29/30 quadros",
    }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Evolução da solução", exact: true })
    .click();
  await page.getByRole("button", { name: /MLP profundo/ }).click();
  await expect(
    page.getByRole("button", { name: /Cena importada Modelo importado/ }),
  ).toBeVisible();
});

test("experimentos importados, ranking, filtros e resumo documentado", async ({
  page,
}, info) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Experimentos", exact: true }).click();
  await expect(
    page.getByText("Transcrito da documentação científica", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Importar experimento", exact: true })
    .click();
  await page
    .getByLabel("Nome do experimento", { exact: true })
    .fill("DoE importado");
  await page
    .getByLabel("Protocolo de dados e avaliação", { exact: true })
    .fill("Split independente de teste");
  const text = [
    ["configuration_id", ...FACTORS, "seed", "validation_error", "status"].join(
      ",",
    ),
    ...[1, 2, 3].flatMap((seed) =>
      [1, 2].map((config) =>
        [
          `cfg-${config}`,
          ...FACTORS.map((f) => (f === "hidden_size" ? 128 * config : 1)),
          seed,
          config + seed / 10,
          "completed",
        ].join(","),
      ),
    ),
  ].join("\n");
  await page
    .getByLabel("runs.csv ou configuration_summary.csv", { exact: true })
    .setInputFiles(file(text, "runs.csv"));
  await page.getByRole("button", { name: "Importar", exact: true }).click();
  await expect(page.getByLabel("Conjunto de experimentos")).not.toHaveValue(
    "documented",
  );
  await expect(
    page.getByText("2 configurações · página 1/1", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("1,200000", { exact: true })).toBeVisible();
  await page
    .getByLabel("Nível do hiperparâmetro", { exact: true })
    .selectOption("128");
  await expect(
    page.getByText("1 configurações · página 1/1", { exact: true }),
  ).toBeVisible();
  await page.screenshot({
    path: info.outputPath("experiments.png"),
    fullPage: true,
  });
});

test("evolução e layout mobile sem transbordamento", async ({ page }, info) => {
  await page.setViewportSize({ width: 393, height: 851 });
  await page.goto("/");
  await expect(page.getByTestId("global-average")).toContainText("4,980");
  await page.screenshot({
    path: info.outputPath("mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page
    .getByRole("button", { name: "Evolução da solução", exact: true })
    .click();
  await page.getByRole("button", { name: /Jogadas semelhantes/ }).click();
  await expect(
    page.getByText(
      "Etapa documentada. Nenhum arquivo de previsão associado foi importado.",
    ),
  ).toBeVisible();
  await page.screenshot({
    path: info.outputPath("evolution-mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.getByRole("button", { name: /Estimativa física/ }).click();
  await page
    .getByRole("button", { name: /HELIOS2024 × Mars Baseline salva/ })
    .click();
  await expect(page.getByTestId("global-average")).toContainText("4,980");
  await page.getByRole("button", { name: "Experimentos", exact: true }).click();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});
