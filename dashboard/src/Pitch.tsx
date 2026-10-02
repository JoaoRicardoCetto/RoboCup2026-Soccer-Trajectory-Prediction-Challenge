import { useEffect, useRef } from "react";
import {
  OBJECTS,
  RIGHT,
  type Frame,
  type Prediction,
  type Scene,
} from "./domain";

export const COLORS = ["#ffb45e", "#ab9dff"];
interface Props {
  scene: Scene;
  frame: Frame;
  future: boolean;
  predictions: Prediction[];
  objects: string[];
  focus: string;
  showTruth: boolean;
  title: string;
  onPick: (id: string) => void;
}

export function Pitch({
  scene,
  frame,
  future,
  predictions,
  objects,
  focus,
  showTruth,
  title,
  onPick,
}: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const hits = useRef<{ id: string; x: number; y: number }[]>([]);
  useEffect(() => {
    const canvas = ref.current!;
    function draw() {
      const width = canvas.getBoundingClientRect().width;
      if (!width) return;
      const height = (width * 82) / 120;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      const ctx = canvas.getContext("2d")!;
      ctx.scale(dpr, dpr);
      const scale = width / 120;
      const x = (v: number) => (v + 60) * scale;
      const y = (v: number) => (v + 41) * scale;
      ctx.fillStyle = "#102e2b";
      ctx.fillRect(0, 0, width, height);
      for (let i = 0; i < 10; i++) {
        ctx.fillStyle = i % 2 ? "#153833" : "#12332f";
        ctx.fillRect(x(-52.5 + i * 10.5), y(-34), 10.5 * scale, 68 * scale);
      }
      ctx.strokeStyle = "#71938a";
      ctx.lineWidth = 1;
      const box = (a: number, b: number, w: number, h: number) =>
        ctx.strokeRect(x(a), y(b), w * scale, h * scale);
      const circle = (a: number, b: number, r: number) => {
        ctx.beginPath();
        ctx.arc(x(a), y(b), r * scale, 0, Math.PI * 2);
        ctx.stroke();
      };
      box(-52.5, -34, 105, 68);
      box(-52.5, -20.16, 16.5, 40.32);
      box(36, -20.16, 16.5, 40.32);
      box(-52.5, -9.16, 5.5, 18.32);
      box(47, -9.16, 5.5, 18.32);
      box(-55, -7.01, 2.5, 14.02);
      box(52.5, -7.01, 2.5, 14.02);
      ctx.beginPath();
      ctx.moveTo(x(0), y(-34));
      ctx.lineTo(x(0), y(34));
      ctx.stroke();
      circle(0, 0, 9.15);
      ctx.fillStyle = "#9bb9ad";
      for (const a of [0, -41.5, 41.5]) {
        ctx.beginPath();
        ctx.arc(x(a), y(0), 1.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.font = `${Math.max(10, width * 0.014)}px system-ui`;
      ctx.fillStyle = "#9bb9ad";
      ctx.textAlign = "left";
      ctx.fillText("ESQUERDA", x(-52.5), y(-37));
      ctx.textAlign = "right";
      ctx.fillText("DIREITA", x(52.5), y(-37));
      ctx.fillStyle = "#71938a";
      ctx.font = `${Math.max(9, width * 0.012)}px system-ui`;
      ctx.fillText(
        future ? "Adversários: último quadro observado" : "Posições observadas",
        x(52.5),
        y(38.2),
      );
      const trails =
        focus === "all" ? objects : objects.includes(focus) ? [focus] : objects;
      const path = (
        frames: Frame[],
        id: string,
        color: string,
        dash: number[] = [],
        alpha = 1,
      ) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = id === "b" ? 2.5 : 1.6;
        ctx.setLineDash(dash);
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        let started = false;
        for (const row of frames) {
          const p = row.points[id];
          if (!p) continue;
          if (!started) {
            ctx.moveTo(x(p.x), y(p.y));
            started = true;
          } else ctx.lineTo(x(p.x), y(p.y));
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      };
      const last = scene.history.at(-1)!;
      for (const id of trails) {
        path(
          scene.history
            .filter((f) => f.id <= (future ? last.id : frame.id))
            .slice(-30),
          id,
          "#a1b9b5",
          [2, 4],
          0.7,
        );
        if (showTruth && scene.truth)
          path(
            [
              last,
              ...scene.truth.filter(
                (f) => f.id > last.id && f.id <= last.id + 30,
              ),
            ],
            id,
            "#5ce4cb",
            [5, 4],
          );
        predictions.forEach((p, i) => path([last, ...p.frames], id, COLORS[i]));
      }
      hits.current = [];
      function marker(
        id: string,
        p: { x: number; y: number },
        color: string,
        hollow = false,
        alpha = 1,
      ) {
        const ball = id === "b";
        const radius = ball ? 4.5 : Math.max(5, Math.min(11, width * 0.013));
        const active = focus === id;
        ctx.globalAlpha = alpha;
        if (active) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(x(p.x), y(p.y), radius + 5, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(x(p.x), y(p.y), radius, 0, Math.PI * 2);
        ctx.fillStyle = hollow ? "#143932" : color;
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = hollow ? 2 : 1;
        ctx.stroke();
        if (!ball) {
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.font = `600 ${Math.max(9, radius)}px system-ui`;
          ctx.fillStyle = hollow ? color : "#102c2b";
          ctx.fillText(id.slice(1), x(p.x), y(p.y) + 0.5);
          ctx.textBaseline = "alphabetic";
        }
        ctx.globalAlpha = 1;
        hits.current.push({ id, x: x(p.x), y: y(p.y) });
      }
      for (const id of RIGHT) {
        const p = (future ? last : frame).points[id];
        if (p) marker(id, p, "#8ba6a0", true, 0.55);
      }
      if (!future) {
        for (const id of OBJECTS)
          marker(
            id,
            frame.points[id],
            id === "b" ? "#ffffff" : "#dbe8e4",
            false,
            objects.includes(id) ? 1 : 0.25,
          );
      } else {
        predictions.forEach((prediction, index) => {
          const row = prediction.frames.find((f) => f.id === frame.id);
          if (row)
            for (const id of OBJECTS)
              marker(
                id,
                row.points[id],
                COLORS[index],
                index > 0,
                objects.includes(id) ? 1 : 0.2,
              );
        });
        const real = showTruth && scene.truth?.find((f) => f.id === frame.id);
        if (real)
          for (const id of OBJECTS)
            marker(
              id,
              real.points[id],
              "#5ce4cb",
              true,
              objects.includes(id) ? 0.95 : 0.15,
            );
      }
    }
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [scene, frame, future, predictions, objects, focus, showTruth]);
  return (
    <figure className="pitch">
      <figcaption>
        <span>{title}</span>
        <span>
          {future ? "Previsão" : "Observação"} · #{frame.id}
        </span>
      </figcaption>
      <canvas
        ref={ref}
        aria-label={`Campo ${title}, quadro ${frame.id}`}
        role="img"
        onClick={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const nearest = hits.current
            .filter((h) => !h.id.startsWith("r"))
            .sort(
              (a, b) =>
                Math.hypot(
                  a.x - event.clientX + rect.left,
                  a.y - event.clientY + rect.top,
                ) -
                Math.hypot(
                  b.x - event.clientX + rect.left,
                  b.y - event.clientY + rect.top,
                ),
            )[0];
          if (
            nearest &&
            Math.hypot(
              nearest.x - event.clientX + rect.left,
              nearest.y - event.clientY + rect.top,
            ) < 22
          )
            onPick(nearest.id);
        }}
      />
    </figure>
  );
}
