"use strict";

require("dotenv").config();

const path = require("path");
const fs = require("fs");
const crypto = require("crypto");
const express = require("express");
const multer = require("multer");
const { GoogleGenerativeAI } = require("@google/generative-ai");
const { GoogleAIFileManager } = require("@google/generative-ai/server");
const { fal } = require("@fal-ai/client");

const PORT = Number(process.env.PORT) || 3000;
const STORAGE_ROOT = path.join(__dirname, "storage");
const TMP_DIR = path.join(STORAGE_ROOT, "_tmp");
const REMIX_DIR = path.join(STORAGE_ROOT, "remixes");
const REMIX_INDEX_PATH = path.join(REMIX_DIR, "_index.json");
const SEEDANCE_PROMPT_FILENAME = "seedance-prompt.txt";

const MAX_UPLOAD_MB = Math.min(
  500,
  Math.max(1, Number(process.env.MAX_UPLOAD_MB) || 200)
);
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const MAX_NOTES = Math.min(
  32000,
  Math.max(100, Number(process.env.MAX_REMIX_NOTES) || 12000)
);
/* gemini-2.0-flash was retired for new API keys; use a current model (override via GEMINI_MODEL). */
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const GEMINI_REMIX_MODEL = process.env.GEMINI_REMIX_MODEL || GEMINI_MODEL;
const SEEDANCE_MODEL = "bytedance/seedance-2.0/text-to-video";
const SEEDANCE_PROMPT_MAX = Math.min(
  12000,
  Math.max(2000, Number(process.env.SEEDANCE_PROMPT_MAX) || 9000)
);
/* fal DurationEnum: auto | 4 … 15 (seconds) */
const SEEDANCE_DURATION_MIN = 4;
const SEEDANCE_DURATION_MAX = 15;
/** Wall-clock window when the user turns off “use full original length” (first N seconds only). */
const REMIX_SOURCE_FIRST_SECONDS = 15;

/** Extra seconds added to inferred Seedance duration when remix notes ask for more spoken copy (clamped with max duration). */
function readVoiceoverBonusSeconds() {
  const n = Number(process.env.SEEDANCE_VO_BONUS_SEC);
  if (!Number.isFinite(n) || n <= 0) {
    return 2;
  }
  return Math.min(5, Math.max(1, Math.floor(n)));
}

/**
 * True when the user likely needs more wall time for voice-over (same visual timeline would be too short).
 */
function remixNotesSuggestExtendedVoiceover(notes) {
  const t = String(notes || "").trim();
  if (!t) {
    return false;
  }
  const s = t.toLowerCase();
  return (
    /проговор|озвуч|зачитай|больше\s+текста|мо(и|й)\s+слов|их\s+слов|словами|разверн(уть|и|ё|е).{0,12}(реч|озвуч|текст)|голосом\s+автора|подробнее\s+(расскаж|объясн)/.test(
      s
    ) ||
    /voice[\s-]*over|read\s+(my|the|this)\s+(text|script|words)|say\s+more|speak\s+(my|the|this|these)\s+words|read\s+aloud|longer\s+(speech|narration|voice)|extra\s+dialogue|more\s+dialogue|\bnarrat/.test(
      s
    )
  );
}

function ensureDirs() {
  fs.mkdirSync(STORAGE_ROOT, { recursive: true });
  fs.mkdirSync(TMP_DIR, { recursive: true });
  fs.mkdirSync(REMIX_DIR, { recursive: true });
}

function safeVideoId(id) {
  if (typeof id !== "string") return null;
  const s = id.trim().replace(/[^a-zA-Z0-9_-]/g, "");
  if (s.length < 8 || s.length > 200) return null;
  return s;
}

function safeRemixProjectId(id) {
  if (typeof id !== "string") return null;
  const s = id.trim().toLowerCase();
  if (!/^[a-f0-9]{8}-[a-f0-9]{4}-[1-5][a-f0-9]{3}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(s)) {
    return null;
  }
  return s;
}

function sleep(ms) {
  return new Promise(function (resolve) {
    setTimeout(resolve, ms);
  });
}

async function waitForFileActive(fileManager, fileName, timeoutMs) {
  const limit = timeoutMs || 12 * 60 * 1000;
  const start = Date.now();
  while (Date.now() - start < limit) {
    const meta = await fileManager.getFile(fileName);
    if (meta.state === "ACTIVE") return meta;
    if (meta.state === "FAILED") {
      const msg = meta.error?.message || "File processing failed";
      throw new Error(msg);
    }
    await sleep(2500);
  }
  throw new Error("Timed out waiting for Gemini to process the video file");
}

function stripModelNoise(text) {
  let t = String(text || "").trim();
  t = t.replace(/^```[a-zA-Z]*\s*\n?/, "").replace(/\n?```\s*$/, "");
  return t.trim();
}

const FAL_ERROR_STORE_MAX = 8000;

function jsonTrimForError(value, maxLen) {
  try {
    const s =
      typeof value === "string" ? value : JSON.stringify(value, null, 0);
    if (!s) return "";
    return s.length > maxLen ? s.slice(0, maxLen) + "\n…[truncated]" : s;
  } catch {
    return String(value).slice(0, maxLen);
  }
}

/**
 * Human-readable line for @fal-ai/client errors (ApiError / ValidationError) and fallbacks.
 */
function formatFalClientError(err) {
  if (err == null) {
    return "[fal.ai] Unknown error";
  }
  if (typeof err === "string") {
    return "[fal.ai] " + err;
  }

  const name = err.name || "";
  const isFalApi = name === "ApiError" || name === "ValidationError";

  if (isFalApi || (typeof err.status === "number" && err.body !== undefined)) {
    const parts = ["[fal.ai]"];
    if (err.message) {
      parts.push(String(err.message));
    }
    if (typeof err.status === "number") {
      parts.push("HTTP " + String(err.status));
    }
    if (err.requestId) {
      parts.push("request_id=" + String(err.requestId));
    }
    if (err.timeoutType) {
      parts.push("timeout_type=" + String(err.timeoutType));
    }
    if (name === "ValidationError") {
      try {
        const fe = err.fieldErrors;
        if (Array.isArray(fe) && fe.length) {
          parts.push("validation=" + jsonTrimForError(fe, 1600));
        }
      } catch {
        /* ignore */
      }
    }
    const b = err.body;
    if (b != null) {
      if (typeof b === "object" && b !== null) {
        if (b.detail != null) {
          parts.push("detail=" + jsonTrimForError(b.detail, 2000));
        } else if (b.errors != null) {
          parts.push("errors=" + jsonTrimForError(b.errors, 1600));
        } else if (b.error != null && b.message == null) {
          parts.push("error=" + jsonTrimForError(b.error, 1200));
        } else {
          parts.push("body=" + jsonTrimForError(b, 2200));
        }
      } else if (typeof b === "string" && b.trim()) {
        parts.push("body=" + jsonTrimForError(b, 1200));
      }
    }
    return parts.filter(Boolean).join(" | ");
  }

  if (err.cause) {
    return formatFalClientError(err.cause) + " || " + (err.message || String(err));
  }

  const msg = err.message || String(err);
  if (/^\[fal\.ai\]/i.test(msg)) {
    return msg;
  }
  return "[fal.ai] " + msg;
}

function storeFalErrorMessage(text) {
  const s = String(text || "");
  if (s.length <= FAL_ERROR_STORE_MAX) {
    return s;
  }
  return s.slice(0, FAL_ERROR_STORE_MAX) + "\n…[stored message truncated at " + FAL_ERROR_STORE_MAX + " chars]";
}

function loadContext(dir) {
  const p = path.join(dir, "context.json");
  if (!fs.existsSync(p)) {
    return { runs: [] };
  }
  try {
    const raw = fs.readFileSync(p, "utf8");
    const j = JSON.parse(raw);
    if (!j || !Array.isArray(j.runs)) return { runs: [] };
    return j;
  } catch {
    return { runs: [] };
  }
}

function saveContext(dir, ctx) {
  fs.writeFileSync(
    path.join(dir, "context.json"),
    JSON.stringify(ctx, null, 2),
    "utf8"
  );
}

function buildMemoryBlock(ctx) {
  if (!ctx.runs || !ctx.runs.length) return "";
  const tail = ctx.runs.slice(-3);
  const blocks = [];
  for (let i = 0; i < tail.length; i++) {
    const r = tail[i];
    const excerpt = String(r.breakdownSnippet || "").slice(0, 700);
    blocks.push(
      "Previous remix direction:\n" +
        (r.remixNotes || "").slice(0, 2000) +
        "\nPrevious breakdown excerpt:\n" +
        excerpt +
        "\n---"
    );
  }
  return blocks.join("\n");
}

async function moveUploadToFinal(tmpPath, finalPath) {
  await fs.promises.mkdir(path.dirname(finalPath), { recursive: true });
  try {
    await fs.promises.rename(tmpPath, finalPath);
  } catch (e) {
    if (e.code !== "EXDEV") throw e;
    await fs.promises.copyFile(tmpPath, finalPath);
    await fs.promises.unlink(tmpPath).catch(function () {});
  }
}

function loadRemixIndex() {
  if (!fs.existsSync(REMIX_INDEX_PATH)) {
    return { nextProjectNumber: 1, projects: [] };
  }
  try {
    const j = JSON.parse(fs.readFileSync(REMIX_INDEX_PATH, "utf8"));
    if (!j || !Array.isArray(j.projects)) {
      return { nextProjectNumber: 1, projects: [] };
    }
    if (typeof j.nextProjectNumber !== "number" || j.nextProjectNumber < 1) {
      j.nextProjectNumber = 1;
    }
    return j;
  } catch {
    return { nextProjectNumber: 1, projects: [] };
  }
}

function saveRemixIndex(data) {
  fs.mkdirSync(REMIX_DIR, { recursive: true });
  const tmp = REMIX_INDEX_PATH + ".tmp";
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2), "utf8");
  fs.renameSync(tmp, REMIX_INDEX_PATH);
}

function mmSsToSeconds(mmStr, ssStr) {
  const mm = parseInt(String(mmStr), 10);
  const ss = parseInt(String(ssStr), 10);
  if (!Number.isFinite(mm) || !Number.isFinite(ss) || mm < 0 || ss < 0 || ss > 59) {
    return null;
  }
  return mm * 60 + ss;
}

function formatMmSsFromSeconds(totalSec) {
  const s = Math.max(0, Math.floor(Number(totalSec) || 0));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return mm + ":" + String(ss).padStart(2, "0");
}

/**
 * Keeps only time-coded segments that overlap [0, wallSec); clips a segment’s end time to wallSec if needed.
 * Assumes segments are roughly chronological (same as Gemini output).
 */
function truncateBreakdownToFirstWallSeconds(text, wallSec) {
  const W = Number(wallSec);
  if (!Number.isFinite(W) || W <= 0) {
    return String(text || "");
  }
  const raw = String(text || "");
  const lines = raw.split(/\r?\n/);
  const headerRe = /^(.+)\(\s*(\d{1,2}):(\d{2})\s*[\u2013\u2014\-]\s*(\d{1,2}):(\d{2})\s*\)\s*:\s*$/;
  const blocks = [];
  let i = 0;
  const preamble = [];
  while (i < lines.length && !headerRe.test(lines[i])) {
    preamble.push(lines[i]);
    i++;
  }
  while (i < lines.length) {
    const line = lines[i];
    const m = line.match(headerRe);
    if (!m) {
      i++;
      continue;
    }
    const start = mmSsToSeconds(m[2], m[3]);
    const end = mmSsToSeconds(m[4], m[5]);
    i++;
    const body = [];
    while (i < lines.length && !headerRe.test(lines[i])) {
      body.push(lines[i]);
      i++;
    }
    blocks.push({
      titlePart: m[1].trimEnd(),
      start: start,
      end: end,
      body: body
    });
  }
  if (!blocks.length) {
    return raw;
  }
  const out = [];
  const preJoin = preamble.join("\n").trim();
  if (preJoin) {
    out.push(preamble.join("\n"));
  }
  for (let j = 0; j < blocks.length; j++) {
    const b = blocks[j];
    if (b.start == null || b.end == null) {
      continue;
    }
    if (b.start >= W) {
      break;
    }
    const endClamped = Math.max(b.start, Math.min(b.end, W));
    const newHeader =
      b.titlePart +
      " (" +
      formatMmSsFromSeconds(b.start) +
      "\u2013" +
      formatMmSsFromSeconds(endClamped) +
      "):";
    out.push(newHeader);
    if (b.body.length) {
      out.push(b.body.join("\n"));
    }
    if (b.end > W) {
      break;
    }
  }
  const joined = out.join("\n").trim();
  return joined || raw;
}

/**
 * Largest segment end time from breakdown time ranges (Gemini format), in seconds.
 * Matches e.g. (0:00–0:15): or 0:04 – 0:10: at line start.
 */
function inferScenarioDurationSeconds(breakdownText) {
  const raw = String(breakdownText || "");
  let maxEnd = 0;
  let any = false;
  const parenRe =
    /\(\s*(\d{1,2}):(\d{2})\s*[\u2013\u2014\-]\s*(\d{1,2}):(\d{2})\s*\)/g;
  let m;
  while ((m = parenRe.exec(raw)) !== null) {
    const end = mmSsToSeconds(m[3], m[4]);
    if (end != null) {
      any = true;
      if (end > maxEnd) {
        maxEnd = end;
      }
    }
  }
  const lineRe =
    /^[^\S\r\n]*(\d{1,2}):(\d{2})\s*[\u2013\u2014\-]\s*(\d{1,2}):(\d{2})\s*:/gm;
  while ((m = lineRe.exec(raw)) !== null) {
    const end = mmSsToSeconds(m[3], m[4]);
    if (end != null) {
      any = true;
      if (end > maxEnd) {
        maxEnd = end;
      }
    }
  }
  if (!any || maxEnd <= 0) {
    return null;
  }
  return maxEnd;
}

function breakdownToSeedanceDurationEnum(breakdownText, opts) {
  const extraRaw =
    opts && Number.isFinite(opts.extraSeconds) && opts.extraSeconds > 0
      ? Math.floor(opts.extraSeconds)
      : 0;
  const extra = Math.min(SEEDANCE_DURATION_MAX, Math.max(0, extraRaw));
  const sec = inferScenarioDurationSeconds(breakdownText);
  if (sec == null) {
    const fb = String(process.env.SEEDANCE_DURATION_FALLBACK || "auto")
      .trim()
      .toLowerCase();
    if (fb === "auto") {
      return "auto";
    }
    const n = parseInt(fb, 10);
    if (Number.isFinite(n)) {
      const c = Math.max(
        SEEDANCE_DURATION_MIN,
        Math.min(SEEDANCE_DURATION_MAX, n + extra)
      );
      return String(c);
    }
    return "auto";
  }
  const rounded = Math.max(1, Math.round(sec)) + extra;
  const clamped = Math.max(
    SEEDANCE_DURATION_MIN,
    Math.min(SEEDANCE_DURATION_MAX, rounded)
  );
  return String(clamped);
}

function parseDeleteAllTextsFlag(body) {
  const v = body && body.deleteAllTexts;
  if (v === undefined || v === null || v === "" || v === false || v === 0) {
    return false;
  }
  if (v === true || v === 1) {
    return true;
  }
  const s = String(v).trim().toLowerCase();
  if (s === "0" || s === "false" || s === "off" || s === "no") {
    return false;
  }
  if (s === "1" || s === "true" || s === "on" || s === "yes") {
    return true;
  }
  return false;
}

/**
 * When true (default), the whole source may inform a ~15s output. When false, only the first REMIX_SOURCE_FIRST_SECONDS of the timeline feed the plan.
 */
function parseUseFullOriginalLengthFlag(body) {
  const v = body && body.useFullOriginalLength;
  if (v === undefined || v === null || v === "") {
    return true;
  }
  if (v === false || v === 0) {
    return false;
  }
  if (v === true || v === 1) {
    return true;
  }
  const s = String(v).trim().toLowerCase();
  if (s === "0" || s === "false" || s === "off" || s === "no") {
    return false;
  }
  if (s === "1" || s === "true" || s === "on" || s === "yes") {
    return true;
  }
  return true;
}

function buildSeedancePrompt(breakdownText, opts) {
  const deleteAllTexts = Boolean(opts && opts.deleteAllTexts);
  const useFullOriginalLength = opts && opts.useFullOriginalLength === false ? false : true;
  const intro =
    "Generate one continuous vertical (9:16) cinematic video that follows this segment-by-segment beat plan. " +
    "Include implied dialogue, voice-over, and on-screen text as described. Match pacing and visual beats.\n\n";
  const body = stripModelNoise(breakdownText);
  const scopeNote = useFullOriginalLength
    ? "\n\nRUNTIME / SCOPE — FULL SOURCE: Output length is capped at about fifteen seconds. The beat plan may describe a longer source; compress the entire narrative arc, key beats, and emotional through-line of that source into one coherent short clip. This is a creative condensation, not a literal shot-for-shot excerpt of a longer timeline."
    : "\n\nRUNTIME / SCOPE — OPENING WINDOW ONLY: The beat plan reflects only the first " +
      REMIX_SOURCE_FIRST_SECONDS +
      " seconds of the original video’s timeline. Stay faithful to that opening; do not invent or import events, settings, or payoffs that would occur only later in a longer cut.";
  const suffixBlock = deleteAllTexts
    ? "\n\nMANDATORY — NO READABLE TEXT IN THE VIDEO IMAGE: Do not render any letters, numbers as graphics, subtitles, lower-thirds, title cards, banners, CTAs with text, buttons with labels, app UI with readable strings, logos with legible words, watermarks with text, or any typography in frame. Keep the same story beats, pacing, and actions from the plan; convey hooks and calls-to-action only through visuals and spoken audio. If the plan mentions on-screen copy, replace it with purely visual storytelling (no glyphs)."
    : "";
  const room = Math.max(
    500,
    SEEDANCE_PROMPT_MAX - intro.length - suffixBlock.length - scopeNote.length
  );
  const trimmed =
    body.length > room ? body.slice(0, room) + "\n\n[plan truncated]" : body;
  return intro + trimmed + scopeNote + suffixBlock;
}

function seedancePromptFilePath(projectId) {
  return path.join(REMIX_DIR, projectId, SEEDANCE_PROMPT_FILENAME);
}

function saveSeedancePromptFile(projectId, promptText) {
  const dir = path.join(REMIX_DIR, projectId);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    seedancePromptFilePath(projectId),
    String(promptText || ""),
    "utf8"
  );
}

function configureFal() {
  const k = process.env.FAL_KEY;
  if (!k || !String(k).trim()) return false;
  fal.config({ credentials: k.trim() });
  return true;
}

async function downloadUrlToFile(url, destPath) {
  const res = await fetch(url, { redirect: "follow" });
  if (!res.ok) {
    const hint = res.statusText ? " " + res.statusText : "";
    throw new Error(
      "[fal.ai] Failed to download generated video (HTTP " +
        res.status +
        hint +
        ")"
    );
  }
  const buf = Buffer.from(await res.arrayBuffer());
  await fs.promises.mkdir(path.dirname(destPath), { recursive: true });
  await fs.promises.writeFile(destPath, buf);
}

async function runSeedanceAndSave(projectId, breakdownText, seedanceOpts) {
  if (!configureFal()) {
    throw new Error("FAL_KEY is not set");
  }
  const so = seedanceOpts || {};
  const prompt = buildSeedancePrompt(breakdownText, so);
  saveSeedancePromptFile(projectId, prompt);
  const durationEnum = breakdownToSeedanceDurationEnum(breakdownText, {
    extraSeconds: so.durationExtraSeconds || 0
  });
  const result = await fal.subscribe(SEEDANCE_MODEL, {
    input: {
      prompt: prompt,
      resolution: "720p",
      duration: durationEnum,
      aspect_ratio: "9:16",
      generate_audio: true
    },
    logs: true
  });
  const videoUrl = result?.data?.video?.url;
  if (!videoUrl) {
    throw new Error(
      "[fal.ai] Seedance completed but response had no video URL | payload=" +
        jsonTrimForError(result, 2200)
    );
  }
  const outDir = path.join(REMIX_DIR, projectId);
  const outPath = path.join(outDir, "output.mp4");
  await downloadUrlToFile(videoUrl, outPath);
  return outPath;
}

function upsertRemixProject(project) {
  const idx = loadRemixIndex();
  const i = idx.projects.findIndex(function (p) {
    return p.id === project.id;
  });
  if (i >= 0) idx.projects[i] = Object.assign({}, idx.projects[i], project);
  else idx.projects.push(project);
  saveRemixIndex(idx);
}

function findRemixProject(id) {
  const idx = loadRemixIndex();
  return idx.projects.find(function (p) {
    return p.id === id;
  });
}

/**
 * Runs Gemini breakdown + Seedance after HTTP response (project already "processing").
 */
async function processRemixJob(projectId) {
  const cur = findRemixProject(projectId);
  if (!cur) {
    console.warn("processRemixJob: missing project", projectId);
    return;
  }
  const dir = path.join(STORAGE_ROOT, cur.sourceVideoId);
  const finalVideoPath = path.join(
    dir,
    "source" + (cur.sourceDiskExt || ".mp4")
  );
  const mimeType = cur.mimeType || "video/mp4";
  const remixNotes = String(cur.remixNotes || "");
  const notesTrim = remixNotes.trim();
  const useFullOriginalLength = cur.useFullOriginalLength !== false;
  const voiceBonus =
    notesTrim && remixNotesSuggestExtendedVoiceover(notesTrim)
      ? readVoiceoverBonusSeconds()
      : 0;
  const seedanceOpts = {
    deleteAllTexts: Boolean(cur.deleteAllTexts),
    durationExtraSeconds: voiceBonus,
    useFullOriginalLength: useFullOriginalLength
  };

  try {
    const ctx = loadContext(dir);
    ctx.videoId = cur.sourceVideoId;
    if (!Array.isArray(ctx.runs)) ctx.runs = [];

    const memoryBlock = buildMemoryBlock(ctx);
    const breakdownGeminiRaw = await runGeminiBreakdown({
      videoPath: finalVideoPath,
      mimeType: mimeType,
      memoryBlock: memoryBlock,
      analyzeFirstWallSecondsOnly: !useFullOriginalLength
    });

    let breakdownFromVideo = breakdownGeminiRaw;
    if (!useFullOriginalLength) {
      breakdownFromVideo = truncateBreakdownToFirstWallSeconds(
        breakdownGeminiRaw,
        REMIX_SOURCE_FIRST_SECONDS
      );
    }

    const breakdownGeminiRawPath = path.join(dir, "breakdown-gemini-raw.txt");
    fs.writeFileSync(breakdownGeminiRawPath, breakdownGeminiRaw + "\n", "utf8");

    const breakdownFromVideoPath = path.join(dir, "breakdown-from-video.txt");
    fs.writeFileSync(
      breakdownFromVideoPath,
      breakdownFromVideo + "\n",
      "utf8"
    );

    let breakdownForSeedance = breakdownFromVideo;
    if (notesTrim) {
      breakdownForSeedance = await runGeminiApplyRemixNotes({
        breakdownFromVideo: breakdownFromVideo,
        remixNotes: notesTrim,
        scopeEditorNote: !useFullOriginalLength
          ? "EDITOR CONSTRAINT: The analysis above is limited to the first " +
            REMIX_SOURCE_FIRST_SECONDS +
            " seconds of the source timeline only. When rewriting for the user’s request, do not introduce beats, reveals, or locations that would occur only after that window."
          : ""
      });
    }

    const breakdownPath = path.join(dir, "breakdown.txt");
    fs.writeFileSync(breakdownPath, breakdownForSeedance + "\n", "utf8");

    ctx.runs.push({
      at: new Date().toISOString(),
      remixNotes: remixNotes,
      model: GEMINI_MODEL,
      remixMergeModel: notesTrim ? GEMINI_REMIX_MODEL : null,
      breakdownFile: "breakdown.txt",
      breakdownFromVideoFile: "breakdown-from-video.txt",
      breakdownGeminiRawFile: "breakdown-gemini-raw.txt",
      remixMergeApplied: Boolean(notesTrim),
      useFullOriginalLength: useFullOriginalLength,
      breakdownSnippet: breakdownForSeedance.slice(0, 800)
    });
    saveContext(dir, ctx);

    const baseName = cur.sourceFileName || "video";
    const stageLabel = notesTrim ? "Gemini → merge → Seedance" : "Gemini → Seedance";
    upsertRemixProject({
      id: projectId,
      titleLine:
        "Project #" +
        cur.number +
        " | " +
        stageLabel +
        " | " +
        String(baseName).slice(0, 72),
      updatedAt: new Date().toISOString()
    });

    if (configureFal()) {
      try {
        await runSeedanceAndSave(
          projectId,
          breakdownForSeedance,
          seedanceOpts
        );
        upsertRemixProject({
          id: projectId,
          status: "completed",
          updatedAt: new Date().toISOString(),
          videoFile: "output.mp4",
          itemsCount: 1,
          falError: null
        });
      } catch (e) {
        console.error("Fal / Seedance error:", e);
        upsertRemixProject({
          id: projectId,
          status: "failed",
          updatedAt: new Date().toISOString(),
          falError: storeFalErrorMessage(formatFalClientError(e)),
          itemsCount: 0
        });
      }
    } else {
      const seedancePrompt = buildSeedancePrompt(
        breakdownForSeedance,
        seedanceOpts
      );
      saveSeedancePromptFile(projectId, seedancePrompt);
      upsertRemixProject({
        id: projectId,
        status: "fal_skipped",
        updatedAt: new Date().toISOString(),
        falError: "FAL_KEY not configured on the server",
        itemsCount: 0
      });
    }
  } catch (e) {
    console.error("processRemixJob:", e);
    upsertRemixProject({
      id: projectId,
      status: "failed",
      updatedAt: new Date().toISOString(),
      falError: e.message || String(e),
      itemsCount: 0,
      titleLine:
        "Project #" +
        cur.number +
        " | Failed | " +
        String(cur.sourceFileName || "video").slice(0, 60)
    });
  }
}

async function runGeminiBreakdown(opts) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || !String(apiKey).trim()) {
    throw new Error("GEMINI_API_KEY is not configured on the server");
  }

  const fileManager = new GoogleAIFileManager(apiKey);
  const upload = await fileManager.uploadFile(opts.videoPath, {
    mimeType: opts.mimeType,
    displayName: path.basename(opts.videoPath)
  });

  const fileName = upload.file?.name;
  if (!fileName) throw new Error("Gemini file upload returned no file name");

  let activeMeta;
  try {
    activeMeta = await waitForFileActive(fileManager, fileName);
  } catch (e) {
    await fileManager.deleteFile(fileName).catch(function () {});
    throw e;
  }

  const genAI = new GoogleGenerativeAI(apiKey);
  const systemInstruction = [
    "You are a professional video script breakdown writer.",
    "",
    "Ground truth: describe ONLY what is actually visible and audible in the attached video.",
    "Do NOT transplant plots, names, dates, brands, slogans, fake backstories, or UI copy from unrelated training illustrations (e.g. quiz apps, past-life hooks, vintage-photo demos). If a detail is unclear, say (not visible) or (inaudible) instead of inventing it.",
    "",
    "Descriptive shape (follow this structure, not any sample storyline):",
    "- Split the full runtime into consecutive segments aligned with structural or narrative beats (opening hook, build, reveal, result, CTA, loop/stinger, etc.). Pick short, specific beat titles that fit THIS clip.",
    "- Each segment is one continuous slice of time; cover the entire video in order with no gaps and no overlaps. A beat may be a few seconds or up to about 15 seconds if the moment stays coherent that long.",
    "",
    "For EVERY segment use exactly this pattern (English):",
    "",
    "<Beat title> (start–end):",
    "One or two dense paragraphs. Weave together framing, subjects, wardrobe, environment, lighting, color treatment, graphics, typography, camera motion, and edits. Quote readable on-screen text when it matters. Describe audio (music mood, rhythm, intelligible voice-over, SFX). When useful for a remake, note how the beat advances flow (contrast, transformation, payoff, return to an opener) — still grounded in what is on screen.",
    "",
    "Optional third line: only if a discrete clickable control is clearly visible, e.g. Button: \"SIGN UP\" (blue).",
    "",
    "Timecodes: use M:SS–M:SS or MM:SS–MM:SS with an en dash between start and end (same style throughout).",
    "",
    "Output ONLY these segment blocks. No preamble, no markdown code fences, no \"Here is\", no meta commentary about your process.",
    "If something is unknown, use concise placeholders: (not visible) or (inaudible).",
    "Describe only what is in the video. Do not apply hypothetical user edits here — a later step will merge change requests if the user provided any."
  ].join("\n");

  const model = genAI.getGenerativeModel({
    model: GEMINI_MODEL,
    systemInstruction: systemInstruction
  });

  const memory = opts.memoryBlock
    ? "Context from earlier runs on this same asset:\n" +
      opts.memoryBlock +
      "\n\n"
    : "";

  const scopeFirst15 =
    opts.analyzeFirstWallSecondsOnly === true
      ? "IMPORTANT — TIME SCOPE: Describe ONLY wall-clock playback from 0:00 through 0:" +
        String(REMIX_SOURCE_FIRST_SECONDS).padStart(2, "0") +
        " (the first " +
        REMIX_SOURCE_FIRST_SECONDS +
        " seconds). Every segment’s time range must fall inside 0:00–0:" +
        String(REMIX_SOURCE_FIRST_SECONDS).padStart(2, "0") +
        ". Do not summarize, preview, tease, or reference anything that happens after that moment in the file.\n\n"
      : "";

  const userText =
    memory + scopeFirst15 + "Analyze the attached video and write the full breakdown.";

  const result = await model.generateContent({
    contents: [
      {
        role: "user",
        parts: [
          { text: userText },
          {
            fileData: {
              fileUri: activeMeta.uri,
              mimeType: activeMeta.mimeType || opts.mimeType
            }
          }
        ]
      }
    ],
    generationConfig: {
      temperature: 0.25,
      maxOutputTokens: 8192
    }
  });

  await fileManager.deleteFile(fileName).catch(function () {});

  const text =
    typeof result.response?.text === "function"
      ? result.response.text()
      : "";
  if (!text || !String(text).trim()) {
    throw new Error("Gemini returned an empty response");
  }
  return stripModelNoise(text);
}

async function runGeminiApplyRemixNotes(opts) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || !String(apiKey).trim()) {
    throw new Error("GEMINI_API_KEY is not configured on the server");
  }

  const genAI = new GoogleGenerativeAI(apiKey);
  const systemInstruction = [
    "You are a senior remix planner for text-to-video generation.",
    "",
    "You receive (1) a factual, time-coded breakdown of an existing video and (2) the user's \"What should we change?\" notes.",
    "Produce ONE rewritten breakdown that the generator can follow end-to-end.",
    "",
    "Rules:",
    "- Keep the same structural pattern as the input: each segment \"<Beat title> (start–end):\" then paragraph(s), optional discrete UI line.",
    "- Preserve chronological order and the same approximate time spans unless the user explicitly asks to retime, compress, or extend; if they do, adjust timestamps consistently across the full script.",
    "- Ground descriptions in the source analysis where the user did not ask for changes. Where they ask for a new look, pace, captions, grade, reframing, tone, music, or narrative emphasis, update the written plan so those targets are clear for generation. If they ask for content that is not in the source footage, describe the intended generated result clearly — do not pretend it was filmed.",
    "- Do not drop whole segments unless the user asks to remove them. Do not contradict known on-screen facts when the user only asked for stylistic changes.",
    "- Output ONLY the segment blocks. No preamble, no markdown fences, no meta commentary."
  ].join("\n");

  const model = genAI.getGenerativeModel({
    model: GEMINI_REMIX_MODEL,
    systemInstruction: systemInstruction
  });

  const scopeNote =
    opts.scopeEditorNote && String(opts.scopeEditorNote).trim()
      ? "\n\n" + String(opts.scopeEditorNote).trim()
      : "";

  const userText =
    "VIDEO ANALYSIS (source breakdown — keep its backbone unless the user asks to change structure):\n\n" +
    opts.breakdownFromVideo +
    scopeNote +
    "\n\n---\n\nWHAT SHOULD WE CHANGE? (user request):\n\n" +
    opts.remixNotes +
    "\n\n---\n\nRewrite the full breakdown accordingly.";

  const result = await model.generateContent({
    contents: [
      {
        role: "user",
        parts: [{ text: userText }]
      }
    ],
    generationConfig: {
      temperature: 0.35,
      maxOutputTokens: 8192
    }
  });

  const text =
    typeof result.response?.text === "function"
      ? result.response.text()
      : "";
  if (!text || !String(text).trim()) {
    throw new Error("Gemini returned an empty remix-merge response");
  }
  return stripModelNoise(text);
}

const upload = multer({
  dest: TMP_DIR,
  limits: { fileSize: MAX_UPLOAD_BYTES, files: 1 },
  fileFilter: function (req, file, cb) {
    if (file.fieldname !== "video") {
      cb(new Error("Unexpected field name"));
      return;
    }
    const mt = String(file.mimetype || "");
    if (!mt.startsWith("video/")) {
      cb(new Error("Only video uploads are allowed"));
      return;
    }
    cb(null, true);
  }
});

ensureDirs();

const app = express();

app.disable("x-powered-by");

/* Folder on disk is "public/", but URLs are from site root — not /public/ */
app.get(["/public", "/public/", "/public/index.html"], function (_req, res) {
  res.redirect(301, "/");
});

app.get("/api/health", function (_req, res) {
  res.json({
    ok: true,
    geminiConfigured: Boolean(
      process.env.GEMINI_API_KEY && String(process.env.GEMINI_API_KEY).trim()
    ),
    falConfigured: Boolean(process.env.FAL_KEY && String(process.env.FAL_KEY).trim())
  });
});

app.get("/api/remix-projects", function (_req, res) {
  try {
    const idx = loadRemixIndex();
    const list = idx.projects
      .slice()
      .sort(function (a, b) {
        return new Date(b.createdAt || 0) - new Date(a.createdAt || 0);
      })
      .map(function (p) {
        return {
          id: p.id,
          number: p.number,
          titleLine: p.titleLine,
          status: p.status,
          createdAt: p.createdAt,
          itemsCount: p.itemsCount,
          sourceVideoId: p.sourceVideoId,
          sourceFileName: p.sourceFileName,
          falError:
            p.falError && (p.status === "failed" || p.status === "fal_skipped")
              ? String(p.falError)
              : null,
          mediaUrl:
            p.status === "completed" && p.videoFile
              ? "/api/remix-projects/" + p.id + "/video"
              : null
        };
      });
    res.json({ projects: list });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "Failed to read remix projects" });
  }
});

app.get("/api/remix-projects/:id/video", function (req, res) {
  const id = safeRemixProjectId(req.params.id);
  if (!id) {
    res.status(400).send("Invalid id");
    return;
  }
  const p = findRemixProject(id);
  if (!p || p.status !== "completed" || !p.videoFile) {
    res.status(404).send("Not found");
    return;
  }
  const abs = path.join(REMIX_DIR, id, p.videoFile);
  if (!fs.existsSync(abs)) {
    res.status(404).send("Missing file");
    return;
  }
  res.setHeader("Content-Type", "video/mp4");
  res.setHeader("Cache-Control", "private, max-age=3600");
  res.sendFile(abs);
});

app.get("/api/remix-projects/:id/seedance-prompt", function (req, res) {
  const id = safeRemixProjectId(req.params.id);
  if (!id) {
    res.status(400).json({ error: "Invalid id" });
    return;
  }
  const p = findRemixProject(id);
  if (!p) {
    res.status(404).json({ error: "Project not found" });
    return;
  }
  const abs = seedancePromptFilePath(id);
  if (!fs.existsSync(abs)) {
    res.status(404).json({
      error: "No saved Seedance prompt for this project yet"
    });
    return;
  }
  try {
    const prompt = fs.readFileSync(abs, "utf8");
    res.json({ prompt: prompt });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: "Failed to read prompt file" });
  }
});

app.post("/api/analyze", upload.single("video"), async function (req, res) {
  let tmpPath = req.file?.path;

  try {
    const videoId = safeVideoId(req.body?.videoId);
    let remixNotes = String(req.body?.remixNotes || "").trim();
    remixNotes = remixNotes.replace(/\u0000/g, "").slice(0, MAX_NOTES);
    const deleteAllTexts = parseDeleteAllTextsFlag(req.body);
    const useFullOriginalLength = parseUseFullOriginalLengthFlag(req.body);

    if (!videoId) {
      res.status(400).json({ error: "Invalid or missing videoId" });
      return;
    }
    if (!req.file) {
      res.status(400).json({ error: "Missing video file" });
      return;
    }

    const dir = path.join(STORAGE_ROOT, videoId);
    fs.mkdirSync(dir, { recursive: true });

    const ext =
      path.extname(req.file.originalname || "") ||
      (req.file.mimetype === "video/webm" ? ".webm" : ".mp4");
    const safeExt = /^\.[a-zA-Z0-9]{1,8}$/.test(ext) ? ext : ".mp4";
    const finalVideoPath = path.join(dir, "source" + safeExt);

    await moveUploadToFinal(req.file.path, finalVideoPath);
    tmpPath = null;

    const idx = loadRemixIndex();
    const projectNumber = idx.nextProjectNumber++;
    const projectId = crypto.randomUUID();
    const baseName =
      path.basename(req.file.originalname || "video") || "video";
    const titleLine =
      "Project #" +
      projectNumber +
      " | In progress | " +
      baseName.slice(0, 72);

    const project = {
      id: projectId,
      number: projectNumber,
      titleLine: titleLine,
      status: "processing",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      itemsCount: 0,
      sourceVideoId: videoId,
      sourceFileName: baseName,
      sourceDiskExt: safeExt,
      mimeType: req.file.mimetype,
      remixNotes: remixNotes,
      deleteAllTexts: deleteAllTexts,
      useFullOriginalLength: useFullOriginalLength,
      videoFile: null,
      falError: null
    };
    idx.projects.push(project);
    saveRemixIndex(idx);

    res.json({
      ok: true,
      accepted: true,
      videoId: videoId,
      storageFolderAbsolute: dir,
      remixProject: {
        id: projectId,
        number: projectNumber,
        titleLine: titleLine,
        status: "processing",
        mediaUrl: null
      },
      message:
        "Project queued. Gemini and Seedance run in the background — check the Remixes tab."
    });

    setImmediate(function () {
      processRemixJob(projectId).catch(function (err) {
        console.error("Background remix job:", err);
      });
    });
  } catch (err) {
    console.error(err);
    const msg =
      err && err.message ? err.message : "Analysis failed";
    res.status(500).json({ error: msg });
  } finally {
    if (tmpPath) {
      fs.unlink(tmpPath, function () {});
    }
  }
});

app.use(
  express.static(path.join(__dirname, "public"), {
    index: "index.html",
    dotfiles: "deny",
    setHeaders: function (res, filePath) {
      if (String(filePath).endsWith(".html")) {
        res.setHeader("Cache-Control", "no-store");
      }
    }
  })
);

app.use(function (err, _req, res, _next) {
  if (!err) {
    _next();
    return;
  }
  if (err instanceof multer.MulterError && err.code === "LIMIT_FILE_SIZE") {
    res.status(413).json({ error: "Video file is too large" });
    return;
  }
  if (err instanceof multer.MulterError) {
    res.status(400).json({ error: err.message || "Upload rejected" });
    return;
  }
  res.status(500).json({ error: err.message || "Request failed" });
});

const httpServer = app.listen(PORT, function () {
  const base = "http://localhost:" + PORT;
  console.log("");
  console.log("  Open in your browser:  " + base + "/");
  console.log("  (not " + base + "/public/ — that path redirects to /)");
  console.log("");
  console.log("  API: " + base + "/api/health");
  console.log("");
});

httpServer.on("error", function (err) {
  if (err && err.code === "EADDRINUSE") {
    console.error("");
    console.error("Port " + PORT + " is already in use (another app or an old node server).");
    console.error("Fix: close that process, or run with a different port, e.g.:");
    console.error('  set PORT=3001&& npm start');
    console.error("On PowerShell:");
    console.error('  $env:PORT=3001; npm start');
    console.error("");
  } else {
    console.error(err);
  }
  process.exit(1);
});
