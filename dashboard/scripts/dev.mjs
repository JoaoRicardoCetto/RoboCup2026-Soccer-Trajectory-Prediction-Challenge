import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
async function freePort(start) {
  for (let port = start; port < start + 100; port++) {
    const free = await new Promise((done) => {
      const server = createServer();
      server.once("error", () => done(false));
      server.listen(port, "127.0.0.1", () => server.close(() => done(true)));
    });
    if (free) return port;
  }
  throw new Error("Nenhuma porta local disponível.");
}
const args = process.argv.slice(2);
const requestedPort = args.includes("--port")
  ? Number(args[args.indexOf("--port") + 1])
  : 5173;
const webPort = await freePort(requestedPort);
const apiPort = await freePort(8787);
const children = [];
let closing = false;
function close(code = 0) {
  if (closing) return;
  closing = true;
  children.forEach((child) => child.kill());
  process.exitCode = code;
}
function launch(command, args, env = process.env) {
  const child = spawn(command, args, {
    cwd: root,
    stdio: "inherit",
    windowsHide: true,
    env,
  });
  children.push(child);
  child.on("error", (error) => {
    console.error(error.message);
    close(1);
  });
  child.on("exit", (code) => close(code ?? 0));
}
launch(process.env.TRAJECTORY_PYTHON || "python", [
  "-u",
  "training/server.py",
  "--port",
  String(apiPort),
  "--origin",
  `http://127.0.0.1:${webPort}`,
]);
launch(
  process.execPath,
  [
    "node_modules/vite/bin/vite.js",
    "--host",
    "127.0.0.1",
    "--port",
    String(webPort),
    "--strictPort",
  ],
  { ...process.env, TRAJECTORY_API: `http://127.0.0.1:${apiPort}` },
);
process.on("SIGINT", () => close());
process.on("SIGTERM", () => close());
