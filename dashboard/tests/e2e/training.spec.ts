import { test, expect } from "@playwright/test";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { OBJECTS } from "../../src/domain";

test("treino real em CPU, parâmetros, artefatos, cancelamento e mobile", async ({
  page,
}, info) => {
  test.setTimeout(120000);
  const folder = await mkdtemp(join(tmpdir(), "trajectory-training-e2e-"));
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  try {
    await page.goto("/");
    await page
      .getByRole("button", { name: "Treinamento", exact: true })
      .click();
    await expect(
      page.getByText("Serviço local conectado", { exact: true }),
    ).toBeVisible({ timeout: 15000 });
    await page
      .getByLabel("Nome da execução", { exact: true })
      .fill("Teste de interface (sintético)");
    await page
      .getByLabel("Protocolo / split", { exact: true })
      .fill("Fixture E2E temporária; sem validade científica");
    await page.getByLabel("Features", { exact: true }).selectOption("standard");
    await page.getByLabel("Dispositivo", { exact: true }).selectOption("cpu");
    for (const [split, label, offset] of [
      ["train", "Treino", 1],
      ["validation", "Validação", 2],
    ] as const) {
      for (const [kind, name] of [
        ["input", "Históricos"],
        ["base", "Previsões-base"],
        ["gt", "Referências reais (30 quadros)"],
      ] as const) {
        const directory = join(folder, split, kind);
        await mkdir(directory, { recursive: true });
        const start = kind === "input" ? 1 : 7;
        const count = kind === "input" ? 6 : 30;
        const text = [
          "#,cycle," +
            OBJECTS.flatMap((id) => [`${id}_x`, `${id}_y`]).join(","),
          ...Array.from({ length: count }, (_, index) =>
            [
              start + index,
              start + index + 99,
              ...OBJECTS.flatMap(() => [
                offset + index / 100 + (kind === "gt" ? 0.1 : 0),
                0,
              ]),
            ].join(","),
          ),
        ].join("\n");
        await writeFile(join(directory, `${split}.tracking.csv`), text);
        await page
          .getByLabel(`${label}: ${name}`, { exact: true })
          .fill(directory);
      }
    }
    await page.getByLabel("Neurônios por camada", { exact: true }).fill("8");
    await page.getByLabel("Camadas ocultas", { exact: true }).fill("1");
    await page.getByLabel("Máximo de épocas", { exact: true }).fill("2");
    await page
      .getByLabel("Alphas para avaliação", { exact: true })
      .fill("0,0.75");
    await page
      .getByRole("button", { name: "Validar configuração", exact: true })
      .click();
    await expect(
      page.getByText("1 cenas de treino · 1 de validação", { exact: true }),
    ).toBeVisible();
    await page
      .getByRole("button", { name: "Iniciar treinamento", exact: true })
      .click();
    await expect(page.getByText("Concluído", { exact: true })).toBeVisible({
      timeout: 60000,
    });
    await expect(page.getByLabel("Progresso do treinamento")).toHaveAttribute(
      "value",
      "2",
    );
    const download = page.waitForEvent("download");
    await page.getByRole("link", { name: "model.pt", exact: true }).click();
    expect((await download).suggestedFilename()).toBe("model.pt");
    await page.screenshot({
      path: info.outputPath("training-desktop.png"),
      fullPage: true,
    });
    await page.setViewportSize({ width: 393, height: 851 });
    await page.screenshot({
      path: info.outputPath("training-mobile.png"),
      fullPage: true,
    });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
    await page
      .getByRole("button", {
        name: "Carregar configuração desta execução",
        exact: true,
      })
      .click();
    await page.getByLabel("Máximo de épocas", { exact: true }).fill("5000");
    await page.getByLabel("Paciência (0 desativa)", { exact: true }).fill("0");
    await page
      .getByRole("button", { name: "Validar configuração", exact: true })
      .click();
    await expect(
      page.getByRole("button", { name: "Iniciar treinamento", exact: true }),
    ).toBeEnabled();
    await page
      .getByRole("button", { name: "Iniciar treinamento", exact: true })
      .click();
    await page
      .getByRole("button", { name: "Cancelar treino", exact: true })
      .click();
    await expect(page.getByText("Cancelado", { exact: true })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    if (!resolve(folder).startsWith(resolve(tmpdir()) + requireSeparator()))
      throw new Error("Diretório temporário fora do escopo");
    await rm(folder, { recursive: true, force: true });
  }
});

function requireSeparator() {
  return process.platform === "win32" ? "\\" : "/";
}

test("treinamento desconectado não impede análise estática", async ({
  page,
}) => {
  await page.route("**/api/training**", (route) =>
    route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({ error: "Serviço offline" }),
    }),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "Treinamento", exact: true }).click();
  await expect(
    page.getByText("Serviço offline", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Iniciar treinamento", exact: true }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Trajetórias", exact: true }).click();
  await expect(page.getByTestId("global-average")).toContainText("4,980");
});
