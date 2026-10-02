import { useState } from "react";
import {
  ArrowRight,
  ExternalLink,
  Play,
  GitBranch,
  FileText,
} from "lucide-react";
import { STAGES } from "./content";
import { assetUrl, type Scene, type SceneEntry } from "./domain";

export function EvolutionView({
  catalog,
  imported,
  onOpen,
}: {
  catalog: SceneEntry[];
  imported: Scene[];
  onOpen: (scene: string, prediction?: string) => void;
}) {
  const [active, setActive] = useState("physical");
  const stage = STAGES.find((s) => s.id === active)!;
  const available = [
    ...catalog.flatMap((s) =>
      s.predictions
        .filter(
          (p) =>
            p.stage === active ||
            (active === "submission" && s.kind === "challenge"),
        )
        .map((p) => ({
          scene: s.id,
          title: s.title,
          prediction: p.id,
          name: p.name,
        })),
    ),
    ...imported.flatMap((s) =>
      s.predictions
        .filter((p) => p.stage === active)
        .map((p) => ({
          scene: s.id,
          title: s.title,
          prediction: p.id,
          name: p.name,
        })),
    ),
  ];
  return (
    <div className="evolution-view">
      <div className="view-intro">
        <span className="eyebrow">DA OBSERVAÇÃO À PREVISÃO</span>
        <h2>Uma solução construída em etapas</h2>
        <p>
          A estimativa inicial recebe correções aprendidas. A pesquisa posterior
          investiga como calibrar o MLP residual.
        </p>
      </div>
      <div className="evolution-layout">
        <nav className="pipeline" aria-label="Etapas da solução">
          {STAGES.map((item, index) => (
            <button
              key={item.id}
              aria-pressed={active === item.id}
              onClick={() => setActive(item.id)}
              className={`${active === item.id ? "active" : ""} ${item.id === "doe" ? "research-stage" : ""}`}
            >
              <span className="step-number">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span>
                <strong>{item.label}</strong>
                <small>{item.short}</small>
              </span>
              <ArrowRight size={16} />
            </button>
          ))}
        </nav>
        <section className="stage-detail">
          <div className="stage-heading">
            <GitBranch size={24} />
            <span className="tag">
              {active === "doe" ? "Pesquisa posterior" : "Receita documentada"}
            </span>
          </div>
          <h2>{stage.label}</h2>
          <p>{stage.detail}</p>
          <div className="io-row">
            <div>
              <span className="eyebrow">ENTRADA</span>
              <strong>{stage.input}</strong>
            </div>
            <ArrowRight size={20} />
            <div>
              <span className="eyebrow">SAÍDA</span>
              <strong>{stage.output}</strong>
            </div>
          </div>
          <div className="formula">{stage.formula}</div>
          <div className="stage-results">
            <h3>Previsões disponíveis</h3>
            {available.length ? (
              available.map((p, i) => (
                <button
                  className="result-link"
                  key={`${p.scene}-${p.prediction}-${i}`}
                  onClick={() => onOpen(p.scene, p.prediction)}
                >
                  <Play size={16} />
                  <span>
                    <strong>{p.title}</strong>
                    <small>{p.name}</small>
                  </span>
                  <ArrowRight size={16} />
                </button>
              ))
            ) : (
              <div className="documented-note">
                <FileText size={20} />
                <p>
                  Etapa documentada. Nenhum arquivo de previsão associado foi
                  importado.
                </p>
              </div>
            )}
          </div>
          <a
            className="source-link"
            href={assetUrl(
              active === "doe" ? "docs/research.md" : "docs/solution.md",
            )}
            target="_blank"
            rel="noreferrer"
          >
            <ExternalLink size={14} />
            Consultar documento de origem
          </a>
        </section>
      </div>
    </div>
  );
}
