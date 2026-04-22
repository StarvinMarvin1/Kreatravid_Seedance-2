"use strict";

/**
 * Frees the TCP listen port used by the app so `npm start` does not hit EADDRINUSE.
 * Respects PORT from .env (if present) or the environment.
 */
const path = require("path");
require("dotenv").config({ path: path.join(__dirname, "..", ".env") });

const { execSync } = require("child_process");

const raw = process.env.PORT;
const port = raw != null && String(raw).trim() !== "" ? Number(raw) : 3000;

if (!Number.isInteger(port) || port < 1 || port > 65535) {
  process.exit(0);
}

if (process.platform === "win32") {
  const ps =
    "$p = Get-NetTCPConnection -LocalPort " +
    port +
    " -State Listen -ErrorAction SilentlyContinue | " +
    "Select-Object -ExpandProperty OwningProcess -Unique; " +
    "if ($p) { $p | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue } }";
  try {
    execSync("powershell -NoProfile -Command " + JSON.stringify(ps), {
      stdio: "inherit"
    });
  } catch {
    /* ignore */
  }
} else {
  try {
    execSync("fuser -k " + port + "/tcp 2>/dev/null", { stdio: "ignore" });
  } catch {
    /* ignore */
  }
}
