"use client";

import { useState } from "react";
import type { OcrResponse, PipelineStep } from "@/lib/types";
import { boundsOf } from "@/lib/image";
import { SAMPLES } from "@/lib/samples";

interface Props {
  imageUrl: string | null;
  fileName: string | null;
  result: OcrResponse | null;
  busy: boolean;
  step: PipelineStep | null;
  showBoxes: boolean;
  onToggleBoxes: () => void;
  activeId: string | null;
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
  onFile: (file: File) => void;
  onPickFile: () => void;
  onSample: (id: string) => void;
}

export default function ImageStage(props: Props) {
  const { imageUrl, result, busy, step, showBoxes, activeId } = props;
  const [dragging, setDragging] = useState(false);

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) props.onFile(f);
  };

  const dims = result?.image;
  const scanning = busy && (step === "detect" || step === "group");

  return (
    <section
      className={`stage ${dragging ? "is-dragging" : ""}`}
      aria-label="Ảnh đầu vào"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={onDrop}
    >
      <div className="stage-bar">
        <div className="stage-bar-left">
          <span className="stage-title">{props.fileName ?? "Ảnh tài liệu đầu vào"}</span>
          {dims && (
            <span className="dim-pill">
              {dims.width} × {dims.height} px
            </span>
          )}
        </div>
        {result && (
          <label className="toggle">
            <input type="checkbox" checked={showBoxes} onChange={props.onToggleBoxes} />
            Hiện khung dòng ({result.lines.length})
          </label>
        )}
      </div>

      <div className="paper">
        {!imageUrl ? (
          <div className="empty">
            <div className="empty-icon" aria-hidden>
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none">
                <rect x="3" y="4" width="18" height="16" rx="2.5" stroke="currentColor" strokeWidth="1.6" />
                <path
                  d="M7 15.5 10.5 12l2.5 2.5 2.5-3 2.5 4"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="9" cy="8.5" r="1.3" fill="currentColor" />
              </svg>
            </div>
            <h2>Thả ảnh đoạn văn vào đây</h2>
            <p>
              Hỗ trợ kéo thả, dán bằng <kbd>Ctrl+V</kbd>, chọn tệp từ máy, hoặc thử nhanh ảnh mẫu. Định dạng JPG, PNG,
              WEBP, BMP (tối đa 10 MB).
            </p>
            <div className="empty-actions">
              <button type="button" className="btn primary" onClick={props.onPickFile}>
                Chọn ảnh từ máy
              </button>
              {SAMPLES.map((s) => (
                <button key={s.id} type="button" className="btn" onClick={() => props.onSample(s.id)}>
                  Thử “{s.label}”
                </button>
              ))}
            </div>
            <div className="empty-pills" aria-hidden>
              <span>PP-OCRv6 tách dòng</span>
              <span>Nắn phối cảnh 4 góc</span>
              <span>4 mô hình Stage 1 · 2 mô hình Fine-tuned</span>
            </div>
          </div>
        ) : (
          <div className="figure">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={imageUrl} alt="Ảnh đoạn văn cần nhận dạng" draggable={false} />
            {scanning && <div className="scan" aria-hidden />}
            {dims && showBoxes && (
              <>
                <svg
                  className="boxes"
                  viewBox={`0 0 ${dims.width} ${dims.height}`}
                  preserveAspectRatio="none"
                  aria-hidden
                >
                  {result!.lines.map((l) => (
                    <polygon
                      key={l.id}
                      points={l.polygon.map((p) => p.join(",")).join(" ")}
                      className={l.id === activeId ? "active" : ""}
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                </svg>
                {result!.lines.map((l, i) => {
                  const b = boundsOf(l.polygon);
                  return (
                    <button
                      key={l.id}
                      type="button"
                      className={`box-hit ${l.id === activeId ? "active" : ""}`}
                      style={{
                        left: `${(b.x / dims.width) * 100}%`,
                        top: `${(b.y / dims.height) * 100}%`,
                        width: `${(b.w / dims.width) * 100}%`,
                        height: `${(b.h / dims.height) * 100}%`,
                      }}
                      aria-label={`Dòng ${i + 1}: ${l.text}`}
                      onMouseEnter={() => props.onHover(l.id)}
                      onMouseLeave={() => props.onHover(null)}
                      onClick={() => props.onSelect(l.id)}
                    >
                      <span className="badge">{i + 1}</span>
                    </button>
                  );
                })}
              </>
            )}
          </div>
        )}
      </div>
      {dragging && <div className="drop-hint">Thả ảnh để nhận dạng</div>}
    </section>
  );
}
