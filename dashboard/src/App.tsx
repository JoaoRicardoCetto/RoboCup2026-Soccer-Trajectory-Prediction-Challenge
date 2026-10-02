import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  CircleHelp,
  GitBranch,
  Map,
  Upload,
  Cpu,
} from "lucide-react";
import { assetUrl, loadScene, type Scene, type SceneEntry } from "./domain";
import { TrajectoryView } from "./TrajectoryView";
import { EvolutionView } from "./EvolutionView";
import { ExperimentsView } from "./ExperimentsView";
import { ImportDialog } from "./ImportDialog";
import { TrainingView } from "./TrainingView";
import type { Experiment } from "./experiments-domain";

export default function App() {
  const [tab, setTab] = useState("trajectories");
  const [catalog, setCatalog] = useState<SceneEntry[]>([]);
  const [imported, setImported] = useState<Scene[]>([]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [sceneId, setSceneId] = useState("example");
  const [scene, setScene] = useState<Scene>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [initialPrediction, setInitialPrediction] = useState<string>();
  const [dialog, setDialog] = useState<"scene" | "experiment" | null>(null);
  const cache = useRef(new globalThis.Map<string, Scene>());
  useEffect(() => {
    const controller = new AbortController();
    fetch(assetUrl("data/catalog.json"), { signal: controller.signal })
      .then((r) => {
        if (!r.ok)
          throw new Error(
            "Catálogo indisponível. Execute npm run prepare:data.",
          );
        return r.json();
      })
      .then(setCatalog)
      .catch((e) => {
        if (e.name !== "AbortError") {
          setError(e.message);
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const local =
      imported.find((s) => s.id === sceneId) ?? cache.current.get(sceneId);
    if (local) {
      setScene(local);
      setLoading(false);
      setError("");
      return;
    }
    const entry = catalog.find((s) => s.id === sceneId);
    if (!entry) return;
    const controller = new AbortController();
    setLoading(true);
    setError("");
    loadScene(entry, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return;
        cache.current.set(result.id, result);
        setScene(result);
        setLoading(false);
      })
      .catch((e) => {
        if (e.name !== "AbortError") {
          setError(e.message);
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [catalog, sceneId, imported]);
  const entries = [
    ...catalog,
    ...imported.filter((s) => !catalog.some((c) => c.id === s.id)),
  ];
  const openScene = (id: string, prediction?: string) => {
    setSceneId(id);
    setInitialPrediction(prediction);
    setTab("trajectories");
  };
  return (
    <div className="app-shell">
      <header className="masthead">
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            setTab("trajectories");
          }}
        >
          <span className="brand-mark">
            <Activity size={24} strokeWidth={1.8} />
          </span>
          <span>
            <strong>Trajectory Lab</strong>
            <small>TITÃS DA ROBÓTICA / SOCCER 2D</small>
          </span>
        </a>
        <div className="header-meta">
          <span className="local-status">Análise local</span>
          <a
            href={assetUrl("docs/solution.md")}
            target="_blank"
            rel="noreferrer"
          >
            Documentação
            <ArrowUpRight size={15} />
          </a>
        </div>
      </header>
      <div className="navigation-band">
        <nav className="main-nav" aria-label="Navegação principal">
          {[
            { id: "trajectories", label: "Trajetórias", icon: Map },
            { id: "evolution", label: "Evolução da solução", icon: GitBranch },
            { id: "experiments", label: "Experimentos", icon: BarChart3 },
            { id: "training", label: "Treinamento", icon: Cpu },
          ].map((item) => (
            <button
              key={item.id}
              aria-current={tab === item.id ? "page" : undefined}
              className={tab === item.id ? "active" : ""}
              onClick={() => setTab(item.id)}
            >
              <item.icon size={17} />
              {item.label}
            </button>
          ))}
        </nav>
        <span className="nav-caption">RoboCup · Trajectory Prediction</span>
      </div>
      <main>
        <div className="page-heading">
          <div>
            <span className="eyebrow">
              {tab === "trajectories"
                ? "EXPLORADOR DE CENAS"
                : "SOCCER SIMULATION 2D"}
            </span>
            <h1>
              {tab === "trajectories"
                ? (scene?.title ?? "Trajetórias em campo")
                : tab === "evolution"
                  ? "Evolução da solução"
                  : tab === "training"
                    ? "Treinamento do modelo"
                    : "Laboratório de experimentos"}
            </h1>
            <p>
              {tab === "trajectories"
                ? (scene?.subtitle ?? "Carregando catálogo…")
                : tab === "evolution"
                  ? "Das estimativas físicas aos modelos residuais"
                  : tab === "training"
                    ? "MLP residual · dados, parâmetros e execução local"
                    : "Configurações, protocolos e resultados de validação"}
            </p>
          </div>
          <div className="heading-actions">
            {tab === "trajectories" && (
              <label className="scene-control">
                Cena
                <select
                  aria-label="Cena"
                  value={sceneId}
                  onChange={(e) => openScene(e.target.value)}
                >
                  {entries.map((s, i) => (
                    <option key={s.id} value={s.id}>
                      {String(i + 1).padStart(2, "0")} · {s.title}
                      {s.id === "example" ? " · exemplo" : ` · ${s.subtitle}`}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {tab !== "training" && (
              <button
                className="primary-button"
                onClick={() =>
                  setDialog(tab === "experiments" ? "experiment" : "scene")
                }
              >
                <Upload size={16} />
                Importar dados
              </button>
            )}
          </div>
        </div>
        {tab === "trajectories" &&
          (loading ? (
            <div className="loading-state" role="status">
              <Activity size={28} />
              <p>Carregando posições e previsões…</p>
            </div>
          ) : error ? (
            <div role="alert" className="error-message">
              {error}
              <button onClick={() => window.location.reload()}>
                Tentar novamente
              </button>
            </div>
          ) : scene ? (
            <TrajectoryView
              key={`${scene.id}-${scene.predictions.length}-${scene.truthAsset?.sha256 ?? ""}-${initialPrediction ?? ""}`}
              scene={scene}
              initialPrediction={initialPrediction}
            />
          ) : null)}
        {tab === "evolution" && (
          <EvolutionView
            catalog={catalog.filter(
              (c) => !imported.some((s) => s.id === c.id),
            )}
            imported={imported}
            onOpen={openScene}
          />
        )}
        {tab === "experiments" && (
          <ExperimentsView
            key={experiments.length}
            experiments={experiments}
            onImport={() => setDialog("experiment")}
          />
        )}
        <div hidden={tab !== "training"}>
          <TrainingView active={tab === "training"} />
        </div>
      </main>
      <footer>
        <span>
          <Activity size={14} />
          Trajectory Lab <b>·</b> Titãs da Robótica
        </span>
        <span>
          <CircleHelp size={14} />
          Previsão offline · horizonte de 30 quadros
        </span>
      </footer>
      {dialog && (
        <ImportDialog
          mode={dialog}
          scene={scene}
          onClose={() => setDialog(null)}
          onScene={(value) => {
            setImported((rows) => [
              ...rows.filter((s) => s.id !== value.id),
              value,
            ]);
            setInitialPrediction(value.predictions.at(-1)?.id);
            setSceneId(value.id);
            setTab("trajectories");
          }}
          onExperiment={(value) => {
            setExperiments((rows) => [...rows, value]);
            setTab("experiments");
          }}
        />
      )}
    </div>
  );
}
