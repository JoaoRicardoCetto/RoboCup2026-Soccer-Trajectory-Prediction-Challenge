import { useEffect, useMemo, useRef, useState } from "react";
import {
  Play,
  Pause,
  SkipBack,
  ChevronLeft,
  ChevronRight,
  Download,
  Maximize,
  Layers,
  Columns2,
  Info,
} from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  evaluate,
  format,
  GROUP_NAMES,
  GROUPS,
  OBJECTS,
  objectLabel,
  truthCoverage,
  type Scene,
} from "./domain";
import { COLORS, Pitch } from "./Pitch";

export function TrajectoryView({
  scene,
  initialPrediction,
}: {
  scene: Scene;
  initialPrediction?: string;
}) {
  const [selected, setSelected] = useState(
    initialPrediction ?? scene.predictions[0].id,
  );
  const [second, setSecond] = useState("");
  const [requestedMode, setMode] = useState("overlay");
  const [group, setGroup] = useState("all");
  const [focus, setFocus] = useState("b");
  const [truth, setTruth] = useState(true);
  const [fullHistory, setFullHistory] = useState(false);
  const [cursor, setCursor] = useState(Math.min(60, scene.history.length));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(() => {
    try {
      return localStorage.getItem("trajectory-speed") || "0.5";
    } catch {
      return "0.5";
    }
  });
  const [notice, setNotice] = useState("");
  const region = useRef<HTMLDivElement>(null);
  const primary =
    scene.predictions.find((p) => p.id === selected) ?? scene.predictions[0];
  const comparison = scene.predictions.find(
    (p) => p.id === second && p.id !== primary.id,
  );
  const mode = comparison || scene.truth ? requestedMode : "overlay";
  const showingTruth = truth || (mode === "split" && !comparison);
  const history = useMemo(
    () => (fullHistory ? scene.history : scene.history.slice(-60)),
    [scene.history, fullHistory],
  );
  const timeline = useMemo(
    () => [...history, ...primary.frames],
    [history, primary],
  );
  const current = timeline[Math.min(cursor, timeline.length - 1)];
  const future = cursor >= history.length;
  const futureIndex = future ? cursor - history.length + 1 : 0;
  const objects = GROUPS[group];
  function pickObject(id: string) {
    if (!objects.includes(id)) setGroup("all");
    setFocus(id);
  }
  const metricObjects =
    focus === "all" ? objects : objects.includes(focus) ? [focus] : objects;
  const metrics = useMemo(
    () => evaluate(primary.frames, scene.truth),
    [primary, scene.truth],
  );
  const detailMetrics = useMemo(
    () => evaluate(primary.frames, scene.truth, metricObjects),
    [primary, scene.truth, metricObjects],
  );
  const comparisonMetrics = useMemo(
    () =>
      comparison
        ? evaluate(comparison.frames, scene.truth, metricObjects)
        : null,
    [comparison, scene.truth, metricObjects],
  );
  const missing = truthCoverage(primary.frames, scene.truth);
  const chart = detailMetrics?.frames.map((f, i) => ({
    ...f,
    comparison: comparisonMetrics?.frames[i].average,
  }));
  useEffect(() => {
    if (!playing) return;
    const interval = window.setInterval(
      () =>
        setCursor((c) => {
          if (c >= timeline.length - 1) {
            setPlaying(false);
            return c;
          }
          return c + 1;
        }),
      100 / Number(speed),
    );
    return () => window.clearInterval(interval);
  }, [playing, timeline.length, speed]);
  async function fullscreen() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await region.current?.requestFullscreen();
    } catch {
      setNotice("Tela cheia indisponível neste navegador.");
    }
  }
  function exportImage() {
    const canvases = Array.from(
      region.current?.querySelectorAll("canvas") ?? [],
    );
    if (!canvases.length) return;
    const output = document.createElement("canvas");
    const context = output.getContext("2d")!;
    output.width = canvases.reduce((sum, canvas) => sum + canvas.width, 0);
    output.height = Math.max(...canvases.map((c) => c.height)) + 70;
    context.fillStyle = "#102e2b";
    context.fillRect(0, 0, output.width, output.height);
    context.fillStyle = "#ffffff";
    context.font = "22px system-ui";
    context.fillText(
      `${scene.title} · quadro #${current.id} · ${primary.name}${comparison ? ` / ${comparison.name}` : ""}`,
      24,
      32,
    );
    let offset = 0;
    for (const canvas of canvases) {
      context.drawImage(canvas, offset, 60);
      offset += canvas.width;
    }
    output.toBlob((blob) => {
      if (!blob) return;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `trajectory-${scene.id}-${current.id}.png`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });
  }
  return (
    <div className="trajectory-view">
      <div className="metrics-strip">
        <div>
          <span>Erro médio global</span>
          <strong data-testid="global-average">
            {format(metrics?.average)} <small>m</small>
          </strong>
          <p>12 objetos · 30 quadros</p>
        </div>
        <div>
          <span>Erro no quadro final</span>
          <strong>
            {format(metrics?.endpoint)} <small>m</small>
          </strong>
          <p>Horizonte de 30 quadros</p>
        </div>
        <div>
          <span>Erro médio da bola</span>
          <strong>
            {format(metrics?.objects.find((o) => o.object === "b")?.average)}{" "}
            <small>m</small>
          </strong>
          <p>Distância à trajetória real</p>
        </div>
        <div className="metric-status">
          <span>Referência</span>
          <strong className={missing ? "status-warn" : "status-good"}>
            {missing ? "Sem avaliação" : "30/30 quadros"}
          </strong>
          <p>{missing ?? "Métricas calculadas nos CSVs"}</p>
        </div>
      </div>
      <div className="workspace" ref={region}>
        <div className="workspace-toolbar">
          <div className="model-selects">
            <label>
              Previsão
              <select
                aria-label="Previsão principal"
                value={primary.id}
                onChange={(e) => {
                  setSelected(e.target.value);
                  if (second === e.target.value) setSecond("");
                }}
              >
                {scene.predictions.map((p) => (
                  <option value={p.id} key={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Comparar com
              <select
                aria-label="Previsão de comparação"
                value={second}
                onChange={(e) => setSecond(e.target.value)}
              >
                <option value="">Sem comparação</option>
                {scene.predictions
                  .filter((p) => p.id !== primary.id)
                  .map((p) => (
                    <option value={p.id} key={p.id}>
                      {p.name}
                    </option>
                  ))}
              </select>
            </label>
          </div>
          <div className="tool-buttons">
            <div className="segmented">
              <button
                aria-label="Sobrepor trajetórias"
                title="Sobrepor trajetórias"
                aria-pressed={mode === "overlay"}
                onClick={() => setMode("overlay")}
              >
                <Layers size={17} />
              </button>
              <button
                aria-label="Comparar lado a lado"
                title="Comparar lado a lado"
                aria-pressed={mode === "split"}
                disabled={!comparison && !scene.truth}
                onClick={() => { setMode("split"); if (!comparison) setTruth(true); }}
              >
                <Columns2 size={17} />
              </button>
            </div>
            <button
              className="icon-button"
              title="Exportar campo como PNG"
              aria-label="Exportar campo como PNG"
              onClick={exportImage}
            >
              <Download size={18} />
            </button>
            <button
              className="icon-button"
              title="Tela cheia"
              aria-label="Tela cheia"
              onClick={fullscreen}
            >
              <Maximize size={18} />
            </button>
          </div>
        </div>
        <div className="field-filters">
          <div className="chips" aria-label="Grupo de objetos">
            {Object.entries(GROUP_NAMES).map(([key, label]) => (
              <button
                key={key}
                className={group === key ? "active" : ""}
                aria-pressed={group === key}
                onClick={() => {
                  setGroup(key);
                  setFocus(key === "ball" ? "b" : "all");
                }}
              >
                {label}
              </button>
            ))}
          </div>
          <label className="inline-label">
            Traçado
            <select
              aria-label="Objeto em destaque"
              value={focus}
              onChange={(e) => setFocus(e.target.value)}
            >
              <option value="all">Grupo completo</option>
              {objects.map((id) => (
                <option value={id} key={id}>
                  {objectLabel(id)}
                </option>
              ))}
            </select>
          </label>
          <label className="check-label">
            <input
              type="checkbox"
              checked={showingTruth}
              disabled={!scene.truth || (mode === "split" && !comparison)}
              onChange={(e) => setTruth(e.target.checked)}
            />
            Trajetória real
          </label>
        </div>
        <div className={`pitches ${mode === "split" ? "split" : ""}`}>
          <Pitch
            scene={scene}
            frame={current}
            future={future}
            predictions={
              mode === "overlay" && comparison
                ? [primary, comparison]
                : [primary]
            }
            objects={objects}
            focus={focus}
            showTruth={showingTruth && (mode === "overlay" || !!comparison)}
            title={
              mode === "overlay" ? "Trajetórias sobrepostas" : primary.name
            }
            onPick={pickObject}
          />
          {mode === "split" && (
            <Pitch
              scene={scene}
              frame={current}
              future={future}
              predictions={comparison ? [comparison] : []}
              objects={objects}
              focus={focus}
              showTruth={showingTruth}
              title={
                comparison?.name ??
                (scene.truth ? "Trajetória real" : "Sem trajetória real")
              }
            onPick={pickObject}
            />
          )}
        </div>
        <div className="legend">
          <span>
            <i style={{ background: COLORS[0] }} />
            {primary.name}
          </span>
          {comparison && (
            <span>
              <i
                style={{ background: mode === "split" ? COLORS[0] : COLORS[1] }}
              />
              {comparison.name}
            </span>
          )}
          {showingTruth && scene.truth && (
            <span>
              <i className="dashed" />
              Trajetória real
            </span>
          )}
          <span>
            <i className="historical" />
            Histórico
          </span>
          <span className="frame-readout" data-testid="frame-readout">
            #{current.id} <b>·</b> ciclo {current.cycle ?? "—"}
          </span>
        </div>
        <div className="playback">
          <button
            className="icon-button"
            title="Voltar ao início"
            aria-label="Voltar ao início"
            onClick={() => {
              setCursor(0);
              setPlaying(false);
            }}
          >
            <SkipBack size={18} />
          </button>
          <button
            className="icon-button"
            aria-label="Quadro anterior"
            title="Quadro anterior"
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.max(0, c - 1));
            }}
          >
            <ChevronLeft size={18} />
          </button>
          <button
            className="play-button"
            aria-label={playing ? "Pausar" : "Reproduzir"}
            title={playing ? "Pausar" : "Reproduzir"}
            onClick={() => {
              if (cursor >= timeline.length - 1) setCursor(0);
              setPlaying(!playing);
            }}
          >
            {playing ? <Pause size={18} /> : <Play size={18} />}
          </button>
          <button
            className="icon-button"
            aria-label="Próximo quadro"
            title="Próximo quadro"
            onClick={() => {
              setPlaying(false);
              setCursor((c) => Math.min(timeline.length - 1, c + 1));
            }}
          >
            <ChevronRight size={18} />
          </button>
          <div className="timeline">
            <div className="timeline-labels">
              <span>Observado · {history.length} quadros</span>
              <button
                onClick={() => {
                  setCursor(history.length);
                  setPlaying(false);
                }}
              >
                Previsão · {futureIndex}/30
              </button>
            </div>
            <div className="timeline-track">
              <input
                type="range"
                aria-label="Quadro da trajetória"
                min={0}
                max={timeline.length - 1}
                value={cursor}
                onChange={(e) => {
                  setPlaying(false);
                  setCursor(Number(e.target.value));
                }}
              />
              <i
                style={{
                  left: `${((history.length - 0.5) / (timeline.length - 1)) * 100}%`,
                }}
              />
            </div>
          </div>
          <select
            aria-label="Velocidade de reprodução"
            value={speed}
            onChange={(e) => {
              setSpeed(e.target.value);
              try {
                localStorage.setItem("trajectory-speed", e.target.value);
              } catch {
                /* Storage is optional. */
              }
            }}
          >
            {["0.25", "0.5", "1", "2"].map((s) => (
              <option key={s} value={s}>
                {s.replace(".", ",")}×
              </option>
            ))}
          </select>
        </div>
        <div className="history-options">
          <label className="check-label">
            <input
              type="checkbox"
              checked={fullHistory}
              onChange={(e) => {
                setFullHistory(e.target.checked);
                setCursor(
                  e.target.checked
                    ? scene.history.length
                    : Math.min(60, scene.history.length),
                );
                setPlaying(false);
              }}
            />
            Histórico completo
          </label>
          <span>Índice # e ciclo do simulador são exibidos separadamente.</span>
        </div>
        {notice && <p role="status">{notice}</p>}
      </div>
      <div className="analysis-grid">
        <section className="chart-section">
          <div className="section-heading">
            <div>
              <span className="eyebrow">DISTÂNCIA À REFERÊNCIA</span>
              <h2>Erro ao longo da previsão</h2>
            </div>
            <span className="subtle">
              {focus === "all" ? GROUP_NAMES[group] : objectLabel(focus)}
            </span>
          </div>
          {chart ? (
            <div className="chart">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={chart}
                  margin={{ top: 10, right: 16, left: -15, bottom: 5 }}
                >
                  <CartesianGrid vertical={false} stroke="#e3e8e7" />
                  <XAxis
                    dataKey="frame"
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 12 }}
                    label={{
                      value: "Quadro futuro",
                      position: "insideBottomRight",
                      offset: -4,
                      fontSize: 12,
                    }}
                  />
                  <YAxis
                    tickLine={false}
                    axisLine={false}
                    tick={{ fontSize: 12 }}
                  />
                  <Tooltip
                    formatter={(v) => `${format(Number(v))} m`}
                    labelFormatter={(v) => `Quadro ${v}`}
                  />
                  <ReferenceLine
                    x={futureIndex}
                    stroke="#82918c"
                    strokeDasharray="3 3"
                  />
                  <Line
                    type="linear"
                    dataKey="average"
                    name={primary.name}
                    stroke="#c77419"
                    strokeWidth={2.3}
                    dot={false}
                    isAnimationActive={false}
                  />
                  {comparisonMetrics && (
                    <Line
                      type="linear"
                      dataKey="comparison"
                      name={comparison?.name}
                      stroke="#7764ba"
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty-state">
              <Info size={24} />
              <h3>{missing}</h3>
              <p>
                Importe a referência correspondente para calcular os erros desta
                cena.
              </p>
            </div>
          )}
        </section>
        <section className="object-section">
          <div className="section-heading">
            <div>
              <span className="eyebrow">12 OBJETOS AVALIADOS</span>
              <h2>Erro por objeto</h2>
            </div>
            <span className="subtle">metros</span>
          </div>
          <div className="object-table">
            <table>
              <thead>
                <tr>
                  <th>Objeto</th>
                  <th>Médio</th>
                  <th>Final</th>
                </tr>
              </thead>
              <tbody>
                {OBJECTS.filter((id) => objects.includes(id)).map((id) => {
                  const score = metrics?.objects.find((o) => o.object === id);
                  return (
                    <tr key={id} className={focus === id ? "selected" : ""}>
                      <td>
                        <button onClick={() => setFocus(id)}>
                          {objectLabel(id)}
                        </button>
                      </td>
                      <td>{format(score?.average)}</td>
                      <td>{format(score?.endpoint)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
      <details className="provenance">
        <summary>Origem dos dados e avaliação</summary>
        <p>Previsão: {primary.asset.source}</p>
        {primary.asset.sha256 && (
          <p className="hash">SHA-256: {primary.asset.sha256}</p>
        )}
        <p>Histórico: {scene.historyAsset.source}</p>
        <p>Referência: {scene.truthAsset?.source ?? "Não disponível"}</p>
        <p>
          Erro euclidiano em metros. A média global usa bola + l1–l11 nos 30
          quadros; filtros alteram o gráfico, não a métrica global. Coordenadas
          do time direito não entram na avaliação. As curvas usam as amostras
          originais.
        </p>
      </details>
    </div>
  );
}
