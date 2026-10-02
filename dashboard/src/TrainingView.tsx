import { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  Play,
  RotateCcw,
  Square,
  Copy,
  RefreshCw,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import schema from "../training/schema.json";
import { format } from "./domain";

type Config = Record<string, string | number>;
type Summary = {
  id: string;
  name: string;
  protocol: string;
  status: string;
  created: string;
};
type Progress = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  best_epoch: number;
  device: string;
};
type Run = Summary & {
  config: Config;
  progress: Progress[];
  artifacts: string[];
  log?: string;
  error?: string;
  finished?: string;
  validation: Validation;
};
type Validation = {
  counts: { train: number; validation: number };
  warning: string;
};
type Environment = {
  python: string;
  torch: string | null;
  cuda: boolean;
  gpu: string | null;
  root: string;
  error?: string;
};
const defaults: Config = {
  ...Object.fromEntries(
    Object.entries(schema).map(([key, spec]) => [key, spec.default]),
  ),
  name: "MLP residual",
  protocol: "",
  feature_mode: "ball_context",
  device: "auto",
  target: "all",
  alphas: "0,0.15,0.25,0.35,0.5,0.65,0.75,0.85,0.95,1.05",
};
const STATUS: Record<string, string> = {
  running: "Em execução",
  completed: "Concluído",
  failed: "Falhou",
  cancelled: "Cancelado",
  interrupted: "Interrompido",
};
const PATH_LABELS = {
  input: "Históricos",
  base: "Previsões-base",
  gt: "Referências reais (30 quadros)",
  heuristic: "Previsões heurísticas",
};

async function api<T>(
  path = "",
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api/training${path}`, {
    signal,
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw new Error(
      "Serviço de treinamento indisponível. Inicie com npm run dev.",
    );
  const result = await response.json();
  if (!response.ok)
    throw new Error(result.error || "Falha no serviço de treinamento.");
  return result;
}

export function TrainingView({ active }: { active: boolean }) {
  const monitor = useRef<HTMLElement>(null);
  const [config, setConfig] = useState<Config>(defaults);
  const [environment, setEnvironment] = useState<Environment>();
  const [runs, setRuns] = useState<Summary[]>([]);
  const [selected, setSelected] = useState("");
  const [run, setRun] = useState<Run>();
  const [connection, setConnection] = useState("Conectando ao serviço local…");
  const [error, setError] = useState("");
  const [validation, setValidation] = useState<Validation>();
  const [busy, setBusy] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const result = await api<{ environment: Environment; runs: Summary[] }>(
          "",
          undefined,
          controller.signal,
        );
        setEnvironment(result.environment);
        setRuns(result.runs);
        setConnection("");
        const id = selected || result.runs[0]?.id;
        if (id) {
          if (!selected) setSelected(id);
          else
            setRun(await api<Run>(`/runs/${id}`, undefined, controller.signal));
        }
      } catch (e) {
        if (!controller.signal.aborted)
          setConnection(
            e instanceof Error ? e.message : "Serviço desconectado.",
          );
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, 2000);
      }
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [active, selected, refresh]);
  function update(key: string, value: string | number) {
    setConfig((previous) => ({ ...previous, [key]: value }));
    setValidation(undefined);
    setError("");
  }
  async function action(kind: "validate" | "start" | "cancel") {
    setBusy(kind);
    setError("");
    try {
      if (kind === "validate")
        setValidation(await api<Validation>("/validate", config));
      if (kind === "start") {
        const result = await api<Run>("/runs", config);
        setSelected(result.id);
        setRun(undefined);
        setRefresh((v) => v + 1);
        if (window.matchMedia("(max-width: 1000px)").matches) {
          monitor.current?.scrollIntoView({ block: "start", behavior: "smooth" });
        }
      }
      if (kind === "cancel" && run) {
        await api(`/runs/${run.id}/cancel`, {});
        setRefresh((v) => v + 1);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Operação não concluída.");
    } finally {
      setBusy("");
    }
  }
  const current = run?.id === selected ? run : undefined;
  const last = current?.progress.at(-1);
  const running = runs.some((item) => item.status === "running");
  const ready = !connection && !!environment?.torch && !environment.error;
  return (
    <div className="training-view">
      <div
        className={`training-environment ${ready ? "connected" : "disconnected"}`}
        role="status"
      >
        <Cpu size={22} />
        <div>
          <strong>
            {connection ||
              (ready ? "Serviço local conectado" : "Dependências incompletas")}
          </strong>
          <span>
            {environment && !connection
              ? `Python ${environment.python} · PyTorch ${environment.torch ?? "indisponível"} · ${environment.cuda ? environment.gpu : "CPU"}`
              : "Treinamento disponível apenas com o serviço Python local."}
          </span>
          {environment?.error && <span>{environment.error}</span>}
        </div>
        <button
          className="icon-button"
          title="Atualizar conexão"
          aria-label="Atualizar conexão"
          onClick={() => setRefresh((v) => v + 1)}
        >
          <RefreshCw size={18} />
        </button>
      </div>
      {error && (
        <p className="error-message" role="alert">
          {error}
        </p>
      )}
      <div className="training-layout">
        <form
          className="training-config"
          onSubmit={(e) => {
            e.preventDefault();
            void action("validate");
          }}
        >
          <fieldset disabled={!!busy}>
            <div className="section-heading">
              <div>
                <span className="eyebrow">MLP RESIDUAL · PYTORCH</span>
                <h2>Configuração do treino</h2>
              </div>
              <button
                type="button"
                className="icon-button"
                title="Restaurar hiperparâmetros padrão"
                aria-label="Restaurar hiperparâmetros padrão"
                onClick={() => {
                  setConfig((value) => ({
                    ...value,
                    ...Object.fromEntries(
                      Object.entries(schema).map(([key, spec]) => [
                        key,
                        spec.default,
                      ]),
                    ),
                  }));
                  setValidation(undefined);
                }}
              >
                <RotateCcw size={17} />
              </button>
            </div>
            <div className="training-inputs">
              <label>
                Nome da execução
                <input
                  required
                  maxLength={200}
                  value={config.name}
                  onChange={(e) => update("name", e.target.value)}
                />
              </label>
              <label>
                Protocolo / split
                <input
                  required
                  maxLength={200}
                  placeholder="HELIOS–CYRUS · split v1"
                  value={config.protocol}
                  onChange={(e) => update("protocol", e.target.value)}
                />
              </label>
            </div>
            <div className="training-inputs">
              <label>
                Features
                <select
                  aria-label="Features"
                  value={config.feature_mode}
                  onChange={(e) => update("feature_mode", e.target.value)}
                >
                  {[
                    "standard",
                    "motion_context",
                    "ball_context",
                    "ball_physics_context",
                    "ball_regime_context",
                  ].map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
              </label>
              <label>
                Dispositivo
                <select
                  aria-label="Dispositivo"
                  value={config.device}
                  onChange={(e) => update("device", e.target.value)}
                >
                  <option value="auto">Automático</option>
                  <option value="cpu">CPU</option>
                  <option value="cuda">CUDA / GPU</option>
                </select>
              </label>
              <label>
                Alvo do residual
                <select
                  aria-label="Alvo do residual"
                  value={config.target}
                  onChange={(e) => update("target", e.target.value)}
                >
                  <option value="all">Bola + l1–l11</option>
                  <option value="ball">Bola</option>
                  <option value="defense">Defesa · l2–l6</option>
                  <option value="support">Apoio · l7–l11</option>
                </select>
              </label>
            </div>
            <section className="training-data">
              <h3>Diretórios dos dados</h3>
              <p className="subtle">
                Caminhos locais absolutos ou relativos à raiz do repositório.
                Referências recortadas nos 30 quadros futuros.
              </p>
              <div className="dataset-columns">
                {(["train", "validation"] as const).map((split) => (
                  <div key={split}>
                    <h4>{split === "train" ? "Treino" : "Validação"}</h4>
                    {Object.entries(PATH_LABELS)
                      .filter(
                        ([key]) =>
                          key !== "heuristic" ||
                          config.feature_mode !== "standard",
                      )
                      .map(([key, label]) => (
                        <label key={key}>
                          {label}
                          <input
                            aria-label={`${split === "train" ? "Treino" : "Validação"}: ${label}`}
                            required
                            value={config[`${split}_${key}`] ?? ""}
                            placeholder={`dados/${split}/${key}`}
                            onChange={(e) =>
                              update(`${split}_${key}`, e.target.value)
                            }
                          />
                        </label>
                      ))}
                  </div>
                ))}
              </div>
            </section>
            <section className="training-parameters">
              <h3>Hiperparâmetros</h3>
              <div className="parameter-grid">
                {Object.entries(schema).map(([key, spec]) => (
                  <label key={key}>
                    {spec.label}
                    <input
                      type="number"
                      required
                      min={spec.min}
                      max={spec.max}
                      step={spec.step}
                      value={config[key]}
                      onChange={(e) =>
                        update(
                          key,
                          e.target.value === "" ? "" : Number(e.target.value),
                        )
                      }
                    />
                  </label>
                ))}
              </div>
              <label>
                Alphas para avaliação
                <input
                  required
                  value={config.alphas}
                  onChange={(e) => update("alphas", e.target.value)}
                />
              </label>
            </section>
            {validation && (
              <div className="training-validation" role="status">
                <CheckCircle2 size={19} />
                <div>
                  <strong>
                    {validation.counts.train} cenas de treino ·{" "}
                    {validation.counts.validation} de validação
                  </strong>
                  <p>{validation.warning}</p>
                </div>
              </div>
            )}
            <div className="training-actions">
              <button
                className="secondary-button"
                disabled={!ready}
                type="submit"
              >
                <CheckCircle2 size={16} />
                {busy === "validate" ? "Validando…" : "Validar configuração"}
              </button>
              <button
                className="primary-button"
                type="button"
                disabled={!ready || !validation || running}
                onClick={() => void action("start")}
              >
                <Play size={16} />
                {busy === "start" ? "Iniciando…" : "Iniciar treinamento"}
              </button>
            </div>
            {running && (
              <p className="subtle">
                Uma execução em andamento. Novos treinos aguardam sua conclusão
                ou cancelamento.
              </p>
            )}
          </fieldset>
        </form>
      <section className="training-monitor" ref={monitor}>
          <div className="section-heading">
            <div>
              <span className="eyebrow">EXECUÇÕES LOCAIS</span>
              <h2>Acompanhamento</h2>
            </div>
            <span className="subtle">{runs.length} execuções</span>
          </div>
          <label>
            Execução
            <select
              aria-label="Execução de treinamento"
              value={selected}
              onChange={(e) => {
                setSelected(e.target.value);
                setRun(undefined);
              }}
            >
              {!runs.length && <option value="">Nenhum treinamento</option>}
              {runs.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} · {STATUS[item.status]} ·{" "}
                  {new Date(item.created).toLocaleString("pt-BR")}
                </option>
              ))}
            </select>
          </label>
          {current ? (
            <>
              <div className="run-heading">
                <div>
                  <strong>{STATUS[current.status]}</strong>
                  <span>{current.protocol}</span>
                </div>
                <button
                  className="icon-button"
                  title="Carregar configuração desta execução"
                  aria-label="Carregar configuração desta execução"
                  disabled={!!busy}
                  onClick={() => {
                    setConfig(current.config);
                    setValidation(undefined);
                  }}
                >
                  <Copy size={17} />
                </button>
                {current.status === "running" && (
                  <button
                    className="secondary-button"
                    disabled={!!busy || !!connection}
                    onClick={() => void action("cancel")}
                  >
                    <Square size={15} />
                    Cancelar treino
                  </button>
                )}
              </div>
              {current.error && (
                <p className="error-message">{current.error}</p>
              )}
              <progress
                max={Number(current.config.epochs)}
                value={last?.epoch ?? 0}
                aria-label="Progresso do treinamento"
              />
              <div className="run-stats">
                <div>
                  <span>Época / limite</span>
                  <strong>
                    {last?.epoch ?? 0} / {current.config.epochs}
                  </strong>
                </div>
                <div>
                  <span>Melhor época</span>
                  <strong>{last?.best_epoch ?? "—"}</strong>
                </div>
                <div>
                  <span>Loss validação</span>
                  <strong>{format(last?.validation_loss, 4)}</strong>
                </div>
              </div>
              <div className="section-heading">
                <h3>Loss por época</h3>
                <span className="subtle">Treino / validação</span>
              </div>
              <div className="training-chart">
                {current.progress.length ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={current.progress}
                      margin={{ top: 12, right: 16, left: -10, bottom: 8 }}
                    >
                      <CartesianGrid vertical={false} stroke="#e3e8e7" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip
                        formatter={(value) => format(Number(value), 6)}
                        labelFormatter={(value) => `Época ${value}`}
                      />
                      <Line
                        name="Treino"
                        dataKey="train_loss"
                        stroke="#16776c"
                        dot={current.progress.length === 1}
                        isAnimationActive={false}
                      />
                      <Line
                        name="Validação"
                        dataKey="validation_loss"
                        stroke="#c77419"
                        dot={current.progress.length === 1}
                        isAnimationActive={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="empty-state">
                    <Cpu size={25} />
                    <p>
                      {current.status === "running"
                        ? "Preparando dados e modelo…"
                        : "Nenhuma época registrada."}
                    </p>
                  </div>
                )}
              </div>
              <p className="subtle">
                Loss inclui pesos da função de custo; o erro de trajetória e o
                melhor alpha ficam no relatório final. Parada antecipada pode
                encerrar antes do limite de épocas.
              </p>
              <h3>Artefatos</h3>
              <div className="training-artifacts">
                {current.artifacts.map((name) => (
                  <a
                    className="secondary-button"
                    key={name}
                    href={`/api/training/runs/${current.id}/files/${name}`}
                    download
                  >
                    <Download size={15} />
                    {name}
                  </a>
                ))}
              </div>
              <h3>Log da execução</h3>
              <pre
                className="training-log"
                tabIndex={0}
                aria-label="Log da execução"
              >
                {current.log || "Aguardando saída do processo…"}
              </pre>
            </>
          ) : (
            <div className="empty-state">
              <Cpu size={30} />
              <h3>
                {selected ? "Carregando execução…" : "Sem execuções locais"}
              </h3>
              <p>MLP residual sobre previsões-base pré-calculadas.</p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
