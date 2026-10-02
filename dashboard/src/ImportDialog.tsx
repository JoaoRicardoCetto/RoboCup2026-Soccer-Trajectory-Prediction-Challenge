import { useEffect, useRef, useState } from "react";
import { Plus, X, Upload } from "lucide-react";
import {
  parseTracking,
  validatePrediction,
  type Scene,
  type Asset,
  type Prediction,
} from "./domain";
import { parseExperiment, type Experiment } from "./experiments-domain";
import { STAGES } from "./content";

interface Props {
  mode: "scene" | "experiment";
  scene?: Scene;
  onClose: () => void;
  onScene: (scene: Scene) => void;
  onExperiment: (experiment: Experiment) => void;
}
export function ImportDialog({
  mode,
  scene,
  onClose,
  onScene,
  onExperiment,
}: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [target, setTarget] = useState("new");
  const [name, setName] = useState("");
  const [protocol, setProtocol] = useState("");
  const [history, setHistory] = useState<File>();
  const [truth, setTruth] = useState<File>();
  const [experimentFile, setExperimentFile] = useState<File>();
  const [predictions, setPredictions] = useState<
    { name: string; stage: string; file?: File }[]
  >([{ name: "", stage: "" }]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  const update = (
    index: number,
    value: Partial<(typeof predictions)[number]>,
  ) =>
    setPredictions((rows) =>
      rows.map((row, i) => (i === index ? { ...row, ...value } : row)),
    );
  async function read(file: File) {
    if (file.size > 50 * 1024 * 1024)
      throw new Error(`${file.name}: limite de 50 MB por arquivo.`);
    return file.text();
  }
  async function asset(file: File): Promise<Asset> {
    const hash = await crypto.subtle.digest(
      "SHA-256",
      await file.arrayBuffer(),
    );
    return {
      source: file.name,
      sha256: Array.from(new Uint8Array(hash))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join(""),
    };
  }
  async function submit() {
    setError("");
    setBusy(true);
    try {
      if (mode === "experiment") {
        if (!experimentFile || !name.trim() || !protocol.trim())
          throw new Error("Informe nome, protocolo e arquivo do experimento.");
        const result = parseExperiment(await read(experimentFile));
        onExperiment({
          id: crypto.randomUUID(),
          name: name.trim(),
          protocol: protocol.trim(),
          source: experimentFile.name,
          ...result,
        });
      } else {
        const current = target === "current" ? scene : undefined;
        if (!current && (!history || !name.trim()))
          throw new Error("Informe nome da cena e arquivo de histórico.");
        const historyFrames =
          current?.history ?? parseTracking(await read(history!));
        const truthFrames = truth
          ? parseTracking(await read(truth))
          : current?.truth;
        const provided = predictions.filter((p) => p.file);
        if (!provided.length && (!current || !truth))
          throw new Error(
            "Selecione ao menos uma previsão, ou uma referência para a cena atual.",
          );
        const names = new Set(current?.predictions.map((p) => p.name) ?? []);
        const imported: Prediction[] = [];
        const sourceName =
          current?.historyAsset.source.split(/[\\/]/).at(-1) ?? history!.name;
        for (const item of provided) {
          if (!item.name.trim())
            throw new Error("Dê um nome para cada previsão.");
          if (names.has(item.name.trim()))
            throw new Error("Cada previsão deve ter um nome diferente.");
          if (item.file!.name !== sourceName)
            throw new Error(
              `O nome do CSV de previsão deve corresponder ao histórico: ${sourceName}.`,
            );
          names.add(item.name.trim());
          const frames = parseTracking(await read(item.file!));
          validatePrediction(historyFrames, frames);
          imported.push({
            id: crypto.randomUUID(),
            name: item.name.trim(),
            stage: item.stage || undefined,
            frames,
            asset: await asset(item.file!),
          });
        }
        if (truth && truth.name !== sourceName)
          throw new Error(
            `O nome do CSV de referência deve corresponder ao histórico: ${sourceName}.`,
          );
        onScene({
          id: current?.id ?? crypto.randomUUID(),
          title: current?.title ?? name.trim(),
          subtitle: "Importação local · nesta sessão",
          imported: true,
          history: historyFrames,
          truth: truthFrames,
          historyAsset: current?.historyAsset ?? (await asset(history!)),
          truthAsset: truth ? await asset(truth) : current?.truthAsset,
          predictions: [...(current?.predictions ?? []), ...imported],
        });
      }
      onClose();
    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Não foi possível importar os arquivos.",
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <dialog ref={dialog} onCancel={onClose} className="import-dialog">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <div className="dialog-heading">
          <div>
            <span className="eyebrow">ARQUIVOS LOCAIS</span>
            <h2>
              {mode === "scene"
                ? "Importar trajetórias"
                : "Importar experimento"}
            </h2>
          </div>
          <button
            type="button"
            className="icon-button"
            onClick={onClose}
            aria-label="Fechar importação"
          >
            <X size={20} />
          </button>
        </div>
        {mode === "experiment" ? (
          <>
            <label>
              Nome do experimento
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Ex.: DoE três níveis"
                required
              />
            </label>
            <label>
              Protocolo de dados e avaliação
              <input
                value={protocol}
                onChange={(e) => setProtocol(e.target.value)}
                placeholder="Ex.: HELIOS–CYRUS · 552/147 · split v1"
                required
              />
            </label>
            <label>
              runs.csv ou configuration_summary.csv
              <input
                type="file"
                accept=".csv"
                required
                onChange={(e) => setExperimentFile(e.target.files?.[0])}
              />
            </label>
            <p className="subtle">
              Cada importação forma um conjunto independente. Execuções com
              status diferente de completed são excluídas da agregação.
            </p>
          </>
        ) : (
          <>
            <label>
              Destino
              <select
                aria-label="Destino"
                value={target}
                onChange={(e) => setTarget(e.target.value)}
              >
                <option value="new">Nova cena</option>
                {scene && (
                  <option value="current">
                    Adicionar à cena atual: {scene.title}
                  </option>
                )}
              </select>
            </label>
            {target === "new" && (
              <>
                <label>
                  Nome da cena
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Equipe A × Equipe B"
                    required
                  />
                </label>
                <label>
                  Histórico observado (.tracking.csv)
                  <input
                    type="file"
                    accept=".csv"
                    required
                    onChange={(e) => setHistory(e.target.files?.[0])}
                  />
                </label>
              </>
            )}
            <label>
              Trajetória real (.tracking.csv, opcional)
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setTruth(e.target.files?.[0])}
              />
            </label>
            <div className="import-predictions">
              {predictions.map((p, i) => (
                <fieldset key={i}>
                  <legend>Previsão {i + 1}</legend>
                  <label>
                    Nome da previsão
                    <input
                      value={p.name}
                      onChange={(e) => update(i, { name: e.target.value })}
                      placeholder="Ex.: MLP residual"
                    />
                  </label>
                  <label>
                    Arquivo de previsão
                    <input
                      type="file"
                      accept=".csv"
                      onChange={(e) => update(i, { file: e.target.files?.[0] })}
                    />
                  </label>
                  <label>
                    Etapa da solução (opcional)
                    <select
                      aria-label="Etapa da solução (opcional)"
                      value={p.stage}
                      onChange={(e) => update(i, { stage: e.target.value })}
                    >
                      <option value="">Sem associação</option>
                      {STAGES.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  {predictions.length > 1 && (
                    <button
                      type="button"
                      className="text-button"
                      onClick={() =>
                        setPredictions((rows) => rows.filter((_, j) => j !== i))
                      }
                    >
                      Remover previsão
                    </button>
                  )}
                </fieldset>
              ))}
            </div>
            <button
              type="button"
              className="secondary-button"
              onClick={() =>
                setPredictions((rows) => [...rows, { name: "", stage: "" }])
              }
            >
              <Plus size={16} />
              Adicionar previsão
            </button>
            <p className="subtle">
              Selecione arquivos da mesma cena, com nomes correspondentes e
              índices # compatíveis. Referências incompletas podem ser
              visualizadas, mas não geram métricas.
            </p>
          </>
        )}
        {error && (
          <div className="error-message" role="alert">
            {error}
          </div>
        )}
        <div className="dialog-footer">
          <span>Sem upload · limite de 50 MB por arquivo</span>
          <button className="primary-button" disabled={busy} type="submit">
            <Upload size={16} />
            {busy ? "Validando…" : "Importar"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
