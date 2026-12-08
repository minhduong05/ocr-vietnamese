"use client";

import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import ImageStage from "./ImageStage";
import ResultPanel from "./ResultPanel";
import PipelineStatus from "./PipelineStatus";
import { IS_MOCK, OCR_API_URL, fetchModels, runOcr } from "@/lib/ocrClient";
import { cropLines, validateImage } from "@/lib/image";
import { SAMPLES, loadSampleFile } from "@/lib/samples";
import {
  STAGE_DEFINITIONS,
  type DemoStage,
  type ModelsResponse,
  type OcrMode,
  type OcrModel,
  type OcrResponse,
  type PipelineStep,
  type StageModelCard,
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

function formatDetector(detector?: string): string {
  if (!detector) return "";
  if (detector === "paddle") return "PP-OCRv6";
  if (detector === "projection") return "Chiếu ngang";
  return detector;
}

export default function Workbench() {
  const [file, setFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [stage, setStage] = useState<DemoStage>("printed_s1");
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
  const [lastRun, setLastRun] = useState<{
    stage: DemoStage;
    mode: OcrMode;
    model: OcrModel;
    cardTitle: string;
    stageLabel: string;
  } | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const runId = useRef(0);
  const fileInput = useRef<HTMLInputElement>(null);

  const currentStage = useMemo(
    () => STAGE_DEFINITIONS.find((s) => s.id === stage) ?? STAGE_DEFINITIONS[0],
    [stage],
  );

  const activeCard: StageModelCard = useMemo(
    () => currentStage.models.find((m) => m.model === model) ?? currentStage.models[0],
    [currentStage, model],
  );

  const apiMode = activeCard.apiMode;
  const activeModel = activeCard.model;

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

  const modelStatus = useCallback(
    (id: OcrModel, m: OcrMode) => models?.models.find((x) => x.id === id)?.modes[m] ?? null,
    [models],
  );

  const isAvailable = useCallback(
    (id: OcrModel, m: OcrMode) => Boolean(models?.models.find((x) => x.id === id)?.modes[m]?.available),
    [models],
  );

  // Khi đổi giai đoạn, giữ cùng kiến trúc nếu có trong giai đoạn mới, hoặc chuyển sang mô hình đầu tiên khả dụng.
  useEffect(() => {
    const inStage = currentStage.models.some((c) => c.model === model);
    if (!inStage) {
      const firstOk =
        (models && currentStage.models.find((c) => isAvailable(c.model, c.apiMode))) ||
        currentStage.models[0];
      if (firstOk && firstOk.model !== model) setModel(firstOk.model);
      return;
    }
    if (!models || isAvailable(activeModel, apiMode)) return;
    const firstOk = currentStage.models.find((c) => isAvailable(c.model, c.apiMode));
    if (firstOk && firstOk.model !== model) setModel(firstOk.model);
  }, [currentStage, models, model, activeModel, apiMode, isAvailable]);

  const recognize = useCallback(
    async (
      target: File,
      url: string,
      targetStage: DemoStage,
      targetCard: StageModelCard,
      stageLabel: string,
    ) => {
      const id = ++runId.current;
      setStatus("running");
      setError(null);
      setResult(null);
      setLines([]);
      setCrops({});
      setActiveId(null);
      try {
        const res = await runOcr({ file: target, mode: targetCard.apiMode, model: targetCard.model }, (s) => {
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
        setLastRun({
          stage: targetStage,
          mode: targetCard.apiMode,
          model: targetCard.model,
          cardTitle: targetCard.title,
          stageLabel,
        });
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
    (next: File, suggestedMode?: OcrMode) => {
      const problem = validateImage(next);
      if (problem) {
        setError(problem);
        if (!file) setStatus("error");
        return;
      }
      const url = URL.createObjectURL(next);
      setFile(next);
      setImageUrl(url);

      // Nếu đang ở tab Hỗn hợp (mixed_s2), giữ nguyên để người thuyết trình có thể thử áp dụng ngược trên ảnh chữ in.
      let targetStageDef = currentStage;
      if (suggestedMode === "printed" && stage === "handwritten_s2") {
        targetStageDef = STAGE_DEFINITIONS[0];
        setStage("printed_s1");
      } else if (suggestedMode === "handwritten" && stage === "printed_s1") {
        targetStageDef = STAGE_DEFINITIONS[1];
        setStage("handwritten_s2");
      }

      const targetCard =
        targetStageDef.models.find((c) => c.model === model) ?? targetStageDef.models[0];

      if (isAvailable(targetCard.model, targetCard.apiMode)) {
        void recognize(next, url, targetStageDef.id, targetCard, targetStageDef.shortLabel);
      } else {
        setResult(null);
        setLines([]);
        setStatus("idle");
      }
    },
    [file, stage, currentStage, model, recognize, isAvailable],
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

  const triggerRun = () => {
    if (file && imageUrl) {
      void recognize(file, imageUrl, currentStage.id, activeCard, currentStage.shortLabel);
    }
  };

  const settingsChanged =
    status === "done" &&
    lastRun !== null &&
    (lastRun.stage !== currentStage.id || lastRun.mode !== apiMode || lastRun.model !== activeModel);
  const busy = status === "running";
  const ready = isAvailable(activeModel, apiMode);
  const current = modelStatus(activeModel, apiMode);
  const live = !IS_MOCK && models !== null;
  const detectorLabel = formatDetector(result?.detector ?? models?.detector);

  return (
    <div className="app" data-stage={currentStage.accent}>
      <header className="masthead">
        <div className="brand">
          <div className="brand-mark" aria-hidden>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
              <path
                d="M4 7V5a1 1 0 0 1 1-1h2M17 4h2a1 1 0 0 1 1 1v2M20 17v2a1 1 0 0 1-1 1h-2M7 20H5a1 1 0 0 1-1-1v-2"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
              />
              <path
                d="M8 9h8M8 12.5h6M8 16h8"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div className="brand-copy">
            <div className="brand-row">
              <h1>OCR tiếng Việt</h1>
              <span className="group-pill">Nhóm 11 · Học sâu &amp; Ứng dụng</span>
            </div>
            <p>Pipeline PP-OCRv6 + nhận dạng chữ in, chữ viết tay và tài liệu hỗn hợp.</p>
          </div>
        </div>

        <div className="status-cluster">
          {live && detectorLabel && (
            <span className="detector-pill" title="Bộ phát hiện vùng chữ đang hoạt động trên backend">
              Detector: <strong>{detectorLabel}</strong>
            </span>
          )}
          <div
            className={`connection ${IS_MOCK ? "is-mock" : live ? "is-live" : "is-down"}`}
            title={
              IS_MOCK
                ? "NEXT_PUBLIC_OCR_API_URL=mock: khung dòng tìm bằng chiếu ngang trên trình duyệt, văn bản là dữ liệu mẫu."
                : live
                  ? `Máy chủ OCR ${OCR_API_URL}, checkpoint tại ${models.checkpoint_dir}`
                  : (modelsError ?? `Đang kết nối ${OCR_API_URL}`)
            }
          >
            <span className="dot" aria-hidden />
            {IS_MOCK
              ? "Chế độ mô phỏng"
              : live
                ? `Model thật · ${models.device.toUpperCase()}`
                : modelsError
                  ? "Chưa nối được máy chủ OCR"
                  : "Đang kết nối máy chủ OCR…"}
            {!IS_MOCK && modelsError && (
              <button type="button" className="link" onClick={() => void loadModels()}>
                Thử lại
              </button>
            )}
          </div>
        </div>
      </header>

      <section className="deck" aria-label="Lộ trình mô hình và thiết lập nhận dạng">
        <div className="deck-top">
          <div className="stage-stepper" role="tablist" aria-label="Giai đoạn thử nghiệm">
            {STAGE_DEFINITIONS.map((item, idx) => {
              const active = item.id === currentStage.id;
              return (
                <Fragment key={item.id}>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={`stage-tab accent-${item.accent} ${active ? "on" : ""}`}
                    onClick={() => setStage(item.id)}
                    disabled={busy}
                  >
                    <span className="stage-num">{item.stepNum}</span>
                    <span className="stage-text">
                      <span className="stage-name">{item.label}</span>
                      <span className="stage-count">{item.countLabel}</span>
                    </span>
                  </button>
                  {idx < STAGE_DEFINITIONS.length - 1 && (
                    <span className="stage-arrow" aria-hidden>
                      <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
                        <path
                          d="M3 8h10M9.5 4.5 13 8l-3.5 3.5"
                          stroke="currentColor"
                          strokeWidth="1.6"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </span>
                  )}
                </Fragment>
              );
            })}
          </div>

          <div className="deck-actions">
            <button type="button" className="btn" onClick={() => fileInput.current?.click()} disabled={busy}>
              <svg width="15" height="15" viewBox="0 0 20 20" fill="none" aria-hidden>
                <path
                  d="M10 13V4m0 0L6.5 7.5M10 4l3.5 3.5M4 13.5v1.5a1.5 1.5 0 0 0 1.5 1.5h9a1.5 1.5 0 0 0 1.5-1.5v-1.5"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              Chọn ảnh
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
              <span className="sr-label">Ảnh mẫu</span>
              <select
                aria-label="Chọn ảnh mẫu"
                value=""
                disabled={busy}
                onChange={(e) => {
                  if (e.target.value) void pickSample(e.target.value);
                }}
              >
                <option value="">Ảnh mẫu…</option>
                {SAMPLES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              className="btn primary"
              disabled={!file || !imageUrl || busy || !ready}
              onClick={triggerRun}
            >
              <svg width="15" height="15" viewBox="0 0 20 20" fill="none" aria-hidden>
                <path
                  d="M6 4.5 15.5 10 6 15.5V4.5Z"
                  fill="currentColor"
                  stroke="currentColor"
                  strokeWidth="1.3"
                  strokeLinejoin="round"
                />
              </svg>
              {busy ? "Đang nhận dạng…" : status === "done" ? "Nhận dạng lại" : "Nhận dạng"}
            </button>
          </div>
        </div>

        <div className="deck-models">
          <div className="stage-caption">
            <span className={`stage-pill accent-${currentStage.accent}`}>{currentStage.shortLabel}</span>
            <p>{currentStage.summary}</p>
          </div>

          <div
            className={`model-grid cols-${currentStage.models.length}`}
            role="radiogroup"
            aria-label={`Chọn mô hình cho ${currentStage.label}`}
          >
            {currentStage.models.map((card) => {
              const selected = card.model === activeModel;
              const ok = !models || isAvailable(card.model, card.apiMode);
              const cardInfo = modelStatus(card.model, card.apiMode);
              return (
                <button
                  key={card.key}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  disabled={busy || !ok}
                  className={`model-card ${selected ? "selected" : ""} ${card.featured ? "featured" : ""} ${
                    !ok ? "unavailable" : ""
                  }`}
                  title={!ok ? (cardInfo?.reason ?? "Chưa có checkpoint") : `${card.title} — ${card.metric}`}
                  onClick={() => setModel(card.model)}
                >
                  <span className="model-card-head">
                    <span className="model-radio" aria-hidden />
                    <span className="model-title">{card.title}</span>
                    {card.badge && (
                      <span className={`model-badge ${card.featured ? "star" : ""}`}>{card.badge}</span>
                    )}
                  </span>
                  <span className="model-card-foot">
                    <span className="model-sub">{card.subtitle}</span>
                    <span className="model-metric">{ok ? card.metric : "Thiếu checkpoint"}</span>
                  </span>
                </button>
              );
            })}
          </div>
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
        <div className="hint switch-banner" role="status">
          <span>
            Đang xem kết quả từ <strong>{lastRun.cardTitle}</strong> ({lastRun.stageLabel}). Đã chọn{" "}
            <strong>{activeCard.title}</strong> ({currentStage.shortLabel}).
          </span>
          <button type="button" className="btn small primary" disabled={busy || !ready} onClick={triggerRun}>
            Chạy so sánh ngay
          </button>
        </div>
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
          onRetry={triggerRun}
          onDismissError={() => setError(null)}
        />
      </main>

      <PipelineStatus
        status={status}
        step={step}
        result={result}
        lineCount={lines.length}
        runLabel={lastRun ? `${lastRun.cardTitle} · ${lastRun.stageLabel}` : undefined}
      />
    </div>
  );
}
