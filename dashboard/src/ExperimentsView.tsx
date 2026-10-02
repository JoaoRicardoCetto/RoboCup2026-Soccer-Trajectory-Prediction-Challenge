import { useMemo, useState } from "react";
import { BarChart3, ExternalLink, Upload } from "lucide-react";
import {
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { DOCUMENTED } from "./content";
import { assetUrl, format } from "./domain";
import { FACTORS, type Experiment } from "./experiments-domain";

export function ExperimentsView({
  experiments,
  onImport,
}: {
  experiments: Experiment[];
  onImport: () => void;
}) {
  const [selected, setSelected] = useState(
    experiments.at(-1)?.id ?? "documented",
  );
  const [factor, setFactor] = useState("hidden_size");
  const [level, setLevel] = useState("all");
  const [query, setQuery] = useState("");
  const [ascending, setAscending] = useState(true);
  const [page, setPage] = useState(0);
  const experiment = experiments.find((e) => e.id === selected);
  const levels = useMemo(
    () =>
      [
        ...new Set(
          experiment?.configurations.map((c) => c.factors[factor]) ?? [],
        ),
      ].sort((a, b) => a - b),
    [experiment, factor],
  );
  const filtered = useMemo(
    () =>
      (experiment?.configurations ?? [])
        .filter(
          (c) =>
            (level === "all" || c.factors[factor] === Number(level)) &&
            c.id.toLowerCase().includes(query.toLowerCase()),
        )
        .sort((a, b) => (ascending ? a.mean - b.mean : b.mean - a.mean)),
    [experiment, level, factor, query, ascending],
  );
  const chart = filtered.map((c) => ({
    ...c,
    x: c.factors[factor],
    uncertainty: c.std ?? 0,
  }));
  const maxPage = Math.max(0, Math.ceil(filtered.length / 25) - 1);
  const currentPage = Math.min(page, maxPage);
  return (
    <div className="experiments-view">
      <div className="view-intro">
        <span className="eyebrow">MLP RESIDUAL · HIPERPARÂMETROS</span>
        <h2>Experimentos e evidências</h2>
        <p>
          Resultados de validação, com protocolo e variabilidade entre sementes
          preservados.
        </p>
      </div>
      <div className="experiment-toolbar">
        <label>
          Conjunto de resultados
          <select
            value={selected}
            aria-label="Conjunto de experimentos"
            onChange={(e) => {
              setSelected(e.target.value);
              setLevel("all");
              setQuery("");
              setPage(0);
            }}
          >
            <option value="documented">Resultados documentados</option>
            {experiments.map((e) => (
              <option key={e.id} value={e.id}>
                {e.name} · {e.protocol}
              </option>
            ))}
          </select>
        </label>
        <button className="secondary-button" onClick={onImport}>
          <Upload size={16} />
          Importar experimento
        </button>
      </div>
      {!experiment ? (
        <>
          <div className="documented-banner">
            <FileBadge />
            <div>
              <strong>Transcrito da documentação científica</strong>
              <p>
                As tabelas completas de execução não estão nesta cópia. Estes
                valores são resumos documentados, não resultados recalculados
                pelo painel.
              </p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="research-table">
              <thead>
                <tr>
                  <th>Etapa</th>
                  <th>Protocolo</th>
                  <th>Escala experimental</th>
                  <th>Sementes da média</th>
                  <th>Erro médio ± DP</th>
                </tr>
              </thead>
              <tbody>
                {DOCUMENTED.map((d) => (
                  <tr key={d.name}>
                    <td>
                      <strong>{d.name}</strong>
                      <small>{d.note}</small>
                    </td>
                    <td>{d.protocol}</td>
                    <td>{d.scale}</td>
                    <td>{d.seeds}</td>
                    <td className="numeric">
                      {format(d.mean, 6)}
                      <small>± {format(d.std, 6)}</small>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="research-notes">
            <section>
              <span className="eyebrow">LEITURA DOS RESULTADOS</span>
              <h3>Triagem não é confirmação</h3>
              <p>
                A menor média em três sementes foi da configuração
                three-level-152. Com dez sementes, a configuração
                three-level-162 passou a liderar. A dispersão ajuda a
                interpretar essa mudança.
              </p>
            </section>
            <section>
              <span className="eyebrow">LIMITES DA COMPARAÇÃO</span>
              <h3>Validação não é teste independente</h3>
              <p>
                A busca inicial usa 171/44 cenas; os DoEs usam 552/147. Não
                compare esses erros diretamente. O teste independente teve
                validação estrutural, mas não possui erro quantitativo
                documentado sem a referência oficial.
              </p>
            </section>
          </div>
          <a
            className="source-link"
            href={assetUrl("docs/research.md")}
            target="_blank"
            rel="noreferrer"
          >
            <ExternalLink size={14} />
            Documentação científica · seções 5–13
          </a>
        </>
      ) : (
        <>
          <div className="documented-banner imported">
            <BarChart3 size={22} />
            <div>
              <strong>{experiment.protocol}</strong>
              <p>
                {experiment.source} · {experiment.configurations.length}{" "}
                configurações · {experiment.skipped} execuções não concluídas
                excluídas
              </p>
            </div>
          </div>
          <div className="experiment-filters">
            <label>
              Hiperparâmetro
              <select
                aria-label="Hiperparâmetro"
                value={factor}
                onChange={(e) => {
                  setFactor(e.target.value);
                  setLevel("all");
                  setPage(0);
                }}
              >
                {FACTORS.map((f) => (
                  <option key={f}>{f}</option>
                ))}
              </select>
            </label>
            <label>
              Nível
              <select
                aria-label="Nível do hiperparâmetro"
                value={level}
                onChange={(e) => {
                  setLevel(e.target.value);
                  setPage(0);
                }}
              >
                <option value="all">Todos</option>
                {levels.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Configuração
              <input
                type="search"
                placeholder="Buscar identificador"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setPage(0);
                }}
              />
            </label>
          </div>
          <div className="section-heading">
            <h3>Erro por {factor}</h3>
            <span className="subtle">
              Barras: ± 1 desvio padrão entre sementes
            </span>
          </div>
          <div className="experiment-chart">
            {chart.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart
                  margin={{ left: 12, right: 24, bottom: 24, top: 16 }}
                >
                  <CartesianGrid stroke="#e3e8e7" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    name={factor}
                    domain={["auto", "auto"]}
                    tick={{ fontSize: 12 }}
                  />
                  <YAxis
                    type="number"
                    dataKey="mean"
                    name="Erro médio"
                    domain={["auto", "auto"]}
                    tick={{ fontSize: 12 }}
                  />
                  <Tooltip
                    content={({ active, payload }) => {
                      const item = payload?.[0]?.payload;
                      return active && item ? (
                        <div className="chart-tooltip">
                          <strong>{item.id}</strong>
                          <p>
                            {factor}: {item.x}
                          </p>
                          <p>Média: {format(item.mean, 6)}</p>
                          <p>
                            DP: {format(item.std, 6)} · n = {item.count}
                          </p>
                        </div>
                      ) : null;
                    }}
                  />
                  <Scatter
                    data={chart}
                    fill="#16776c"
                    isAnimationActive={false}
                  >
                    <ErrorBar
                      isAnimationActive={false}
                      dataKey="uncertainty"
                      direction="y"
                      width={4}
                      stroke="#7e9e98"
                    />
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <div className="empty-state">
                <p>Nenhuma configuração corresponde aos filtros.</p>
              </div>
            )}
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Configuração</th>
                  <th>{factor}</th>
                  <th>
                    <button onClick={() => setAscending((v) => !v)}>
                      Erro médio {ascending ? "↑" : "↓"}
                    </button>
                  </th>
                  <th>Desvio padrão</th>
                  <th>Sementes</th>
                </tr>
              </thead>
              <tbody>
                {filtered
                  .slice(currentPage * 25, currentPage * 25 + 25)
                  .map((c) => (
                    <tr key={c.id}>
                      <td>
                        <details>
                          <summary>{c.id}</summary>
                          <dl className="factor-details">
                            {FACTORS.map((f) => (
                              <div key={f}>
                                <dt>{f}</dt>
                                <dd>{c.factors[f]}</dd>
                              </div>
                            ))}
                          </dl>
                        </details>
                      </td>
                      <td>{c.factors[factor]}</td>
                      <td>{format(c.mean, 6)}</td>
                      <td>{format(c.std, 6)}</td>
                      <td>{c.count}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <div className="pagination">
            <span>
              {filtered.length} configurações · página {currentPage + 1}/
              {maxPage + 1}
            </span>
            <button
              disabled={currentPage === 0}
              onClick={() => setPage(currentPage - 1)}
            >
              Anterior
            </button>
            <button
              disabled={currentPage === maxPage}
              onClick={() => setPage(currentPage + 1)}
            >
              Próxima
            </button>
          </div>
          <p className="subtle">
            Resultados restritos a este arquivo e protocolo. Desvio padrão
            amostral; uma única semente não permite estimá-lo.
          </p>
        </>
      )}
    </div>
  );
}
function FileBadge() {
  return <span className="document-badge">DOC</span>;
}
