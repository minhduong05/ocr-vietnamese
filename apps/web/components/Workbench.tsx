"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ImageStage from "./ImageStage";
import ResultPanel from "./ResultPanel";
import PipelineStatus from "./PipelineStatus";
import { IS_MOCK, OCR_API_URL, fetchModels, runOcr } from "@/lib/ocrClient";
import { cropLines, validateImage } from "@/lib/image";
import { SAMPLES, loadSampleFile } from "@/lib/samples";
import {
  MODE_OPTIONS,
  MODEL_OPTIONS,
  type ModelsResponse,
  type OcrMode,
  type OcrModel,
  type OcrResponse,
  type PipelineStep,
} from "@/lib/types";

export type RunStatus = "idle" | "running" | "done" | "error";

export interface EditableLine {
  id: string;
  original: string;
  text: string;
  confidence: number;
  /** false: decoder chưa sinh ký hiệu kết thúc, dòng có thể bị lặp hoặc cụt. */
  finished: boolean;
}

export default function Workbench() {
  const [file, setFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [mode, setMode] = useState<OcrMode>("printed");
  const [model, setModel] = useState<OcrModel>("crnn");
  const [status, setStatus] = useState<RunStatus>("idle");
  const [step, setStep] = useState<PipelineStep | null>(null);
  const [result, setResult] = useState<OcrResponse | null>(null);
  const [lines, setLines] = useState<EditableLine[]>([]);
  const [crops, setCrops] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [focusRequest, setFocusRequest] = useState<{ id: string; n: number } | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [lastRun, setLastRun] = useState<{ mode: OcrMode; model: OcrModel } | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const runId = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    };
  }, [imageUrl]);

  const loadModels = useCallback(async () => {
    setModelsError(null);
    try {
      setModels(await fetchModels());
    } catch (e) {
      setModels(null);
      setModelsError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  const modelStatus = (id: OcrModel, m: OcrMode) =>
    models?.models.find((x) => x.id === id)?.modes[m] ?? null;
  const isAvailable = useCallback(
    (id: OcrModel, m: OcrMode) => Boolean(models?.models.find((x) => x.id === id)?.modes[m]?.available),
    [models],
  );

  // Đổi kiểu chữ mà model đang chọn chưa có checkpoint thì chuyển sang model đầu tiên dùng được.
  useEffect(() => {
    if (!models || isAvailable(model, mode)) return;
    const first = MODEL_OPTIONS.find((o) => isAvailable(o.id, mode));
    if (first) setModel(first.id);
  }, [models, mode, model, isAvailable]);

  const recognize = useCallback(
    async (target: File, url: string, m: OcrMode, mdl: OcrModel) => {
      const id = ++runId.current;
      setStatus("running");
      setError(null);
      setResult(null);
      setLines([]);
      setCrops({});
      setActiveId(null);
      try {
        const res = await runOcr({ file: target, mode: m, model: mdl }, (s) => {
          if (runId.current === id) setStep(s);
        });
        if (runId.current !== id) return;
        setResult(res);
        setLines(
          res.lines.map((l) => ({
            id: l.id,
            original: l.text.normalize("NFC"),
            text: l.text.normalize("NFC"),
            confidence: l.confidence,
            finished: l.finished !== undefined ? l.finished : l.no_eos !== true,
          })),
        );
        setLastRun({ mode: m, model: mdl });
        setStatus("done");
        setStep(null);
        cropLines(url, res.lines)
          .then((c) => runId.current === id && setCrops(c))
          .catch(() => undefined);
      } catch (e) {
        if (runId.current !== id) return;
        setError(e instanceof Error ? e.message : String(e));
        setStatus("error");
        setStep(null);
      }
    },
    [],
  );

  const acceptFile = useCallback(
    (next: File, nextMode?: OcrMode) => {
      const problem = validateImage(next);
      if (problem) {
        setError(problem);
        if (!file) setStatus("error");
        return;
      }
      const url = URL.createObjectURL(next);
      setFile(next);
      setImageUrl(url);
      const m = nextMode ?? mode;
      if (nextMode) setMode(nextMode);
      // Chỉ tự nhận dạng khi model đã sẵn sàng; nếu chưa, người dùng thấy lý do ở thanh thiết lập.
      if (isAvailable(model, m)) void recognize(next, url, m, model);
      else {
        setResult(null);
        setLines([]);
        setStatus("idle");
      }
    },
    [file, mode, model, recognize, isAvailable],
  );

  // Dán ảnh bằng Ctrl+V ở bất kỳ đâu trên trang.
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith("image/"));
      const pasted = item?.getAsFile();
      if (!pasted) return;
      e.preventDefault();
      const ext = pasted.type.split("/")[1] || "png";
      acceptFile(new File([pasted], `anh-dan.${ext}`, { type: pasted.type }));
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [acceptFile]);

  const pickSample = async (sampleId: string) => {
    const sample = SAMPLES.find((s) => s.id === sampleId);
    if (!sample) return;
    try {
      acceptFile(await loadSampleFile(sample), sample.mode);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const updateLine = (id: string, text: string) =>
    setLines((prev) => prev.map((l) => (l.id === id ? { ...l, text } : l)));

  const selectFromImage = (id: string) => {
    setActiveId(id);
    setFocusRequest((prev) => ({ id, n: (prev?.n ?? 0) + 1 }));
  };

  const settingsChanged =
    status === "done" && lastRun !== null && (lastRun.mode !== mode || lastRun.model !== model);
  const busy = status === "running";
  const ready = isAvailable(model, mode);
  const current = modelStatus(model, mode);
  const live = !IS_MOCK && models !== null;

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <h1>OCR tiếng Việt</h1>
          <p>Nhận dạng đoạn văn chữ in và chữ viết tay. Nhóm 11, môn Học sâu và Ứng dụng.</p>
        </div>
        <div
          className={`connection ${IS_MOCK ? "is-mock" : live ? "is-live" : "is-down"}`}
          title={
            IS_MOCK
              ? "NEXT_PUBLIC_OCR_API_URL=mock: khung dòng được tìm bằng thuật toán đơn giản trên trình duyệt, văn bản là dữ liệu giữ chỗ."
              : live
                ? `Máy chủ OCR ${OCR_API_URL}, checkpoint ở ${models.checkpoint_dir}`
                : (modelsError ?? `Đang kết nối ${OCR_API_URL}`)
          }
        >
          <span className="dot" aria-hidden />
          {IS_MOCK
            ? "Chế độ mô phỏng, chưa nối model"
            : live
              ? `Model thật, chạy trên ${models.device.toUpperCase()}`
              : modelsError
                ? "Chưa kết nối được máy chủ OCR"
                : "Đang kết nối máy chủ OCR…"}
          {!IS_MOCK && modelsError && (
            <button type="button" className="link" onClick={() => void loadModels()}>
              Thử lại
            </button>
          )}
        </div>
      </header>

      <section className="controls" aria-label="Thiết lập nhận dạng">
        <div className="control-group">
          <button type="button" className="btn" onClick={() => fileInput.current?.click()} disabled={busy}>
            Chọn ảnh từ máy
          </button>
          <input
            ref={fileInput}
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) acceptFile(f);
              e.target.value = "";
            }}
          />
          <label className="field">
            <span>Ảnh mẫu</span>
            <select
              value=""
              disabled={busy}
              onChange={(e) => {
                if (e.target.value) void pickSample(e.target.value);
              }}
            >
              <option value="">Chọn ảnh mẫu…</option>
              {SAMPLES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="control-group">
          <div className="segmented" role="radiogroup" aria-label="Kiểu chữ">
            {MODE_OPTIONS.map((o) => (
              <button
                key={o.id}
                type="button"
                role="radio"
                aria-checked={mode === o.id}
                className={mode === o.id ? "on" : ""}
                onClick={() => setMode(o.id)}
                disabled={busy}
              >
                {o.label}
              </button>
            ))}
          </div>
          <label className="field">
            <span>Mô hình</span>
            <select value={model} onChange={(e) => setModel(e.target.value as OcrModel)} disabled={busy}>
              {MODEL_OPTIONS.map((o) => {
                const ok = !models || isAvailable(o.id, mode);
                return (
                  <option key={o.id} value={o.id} disabled={!ok}>
                    {o.label}
                    {ok ? "" : " (chưa có checkpoint)"}
                  </option>
                );
              })}
            </select>
          </label>
          <button
            type="button"
            className="btn primary"
            disabled={!file || !imageUrl || busy || !ready}
            onClick={() => file && imageUrl && recognize(file, imageUrl, mode, model)}
          >
            {busy ? "Đang nhận dạng…" : status === "done" ? "Nhận dạng lại" : "Nhận dạng"}
          </button>
        </div>
      </section>

      {!IS_MOCK && modelsError && (
        <p className="hint warn" role="alert">
          {modelsError}
        </p>
      )}
      {models && !ready && (
        <p className="hint warn" role="status">
          {current?.reason ?? "Model này chưa dùng được với kiểu chữ đã chọn."}
          {current?.drive_source ? ` Tệp trên Drive của nhóm: ${current.drive_source}.` : ""}
        </p>
      )}
      {settingsChanged && (
        <p className="hint" role="status">
          Bạn đã đổi kiểu chữ hoặc mô hình. Bấm “Nhận dạng lại” để áp dụng.
        </p>
      )}

      <main className="workspace">
        <ImageStage
          imageUrl={imageUrl}
          fileName={file?.name ?? null}
          result={result}
          busy={busy}
          step={step}
          showBoxes={showBoxes}
          onToggleBoxes={() => setShowBoxes((v) => !v)}
          activeId={activeId}
          onHover={setActiveId}
          onSelect={selectFromImage}
          onFile={acceptFile}
          onPickFile={() => fileInput.current?.click()}
          onSample={pickSample}
        />
        <ResultPanel
          status={status}
          error={error}
          fileName={file?.name ?? null}
          result={result}
          lines={lines}
          crops={crops}
          activeId={activeId}
          focusRequest={focusRequest}
          onHover={setActiveId}
          onChange={updateLine}
          onRetry={() => file && imageUrl && recognize(file, imageUrl, mode, model)}
          onDismissError={() => setError(null)}
        />
      </main>

      <PipelineStatus status={status} step={step} result={result} lineCount={lines.length} />
    </div>
  );
}
