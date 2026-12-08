/**
 * Hợp đồng dữ liệu giữa web và backend OCR (apps/api),
 * kèm cấu hình 3 giai đoạn trình bày:
 *   1. Chữ in (Stage 1): 4 mô hình gốc → chọn 2 mô hình tốt nhất (CRNN, CNN + Transformer)
 *   2. Chữ viết tay (Stage 2): 2 mô hình tốt nhất được full fine-tune
 *   3. Hỗn hợp · In & Viết tay: áp dụng ngược 2 mô hình đã fine-tune cho văn bản hỗn hợp / chữ in
 */

export type OcrMode = "printed" | "handwritten";
export type OcrModel = "crnn" | "transformer" | "moe_aux_ctc" | "moe_position_attention";
export type DemoStage = "printed_s1" | "handwritten_s2" | "mixed_s2";

/** Điểm [x, y] theo pixel của ảnh gốc. */
export type Point = [number, number];

export interface OcrLine {
  id: string;
  /** Tứ giác bao dòng chữ (4 điểm, theo chiều kim đồng hồ từ góc trên trái), toạ độ ảnh gốc. */
  polygon: Point[];
  /** Văn bản recognizer đọc được, đã chuẩn hoá NFC. */
  text: string;
  /** Độ tin cậy 0..1: trung bình xác suất của các ký tự được chọn. */
  confidence: number;
  /** false nếu decoder chưa sinh ký hiệu kết thúc trong giới hạn bước (dòng có thể bị lặp). */
  finished?: boolean;
  /** true nếu decoder chạm giới hạn bước mà chưa sinh EOS (tương đương !finished). */
  no_eos?: boolean;
}

export interface OcrResponse {
  image: { width: number; height: number };
  /** Các dòng đã sắp theo thứ tự đọc. */
  lines: OcrLine[];
  /** Toàn văn đã ghép bằng dấu xuống dòng. */
  text?: string;
  timing: { detection_ms: number; recognition_ms: number; total_ms: number };
  model: { id?: string; name: OcrModel; mode: OcrMode; version?: string | null };
  /** Thiết bị chạy model, ví dụ "cpu" hoặc "cuda". */
  device?: string;
  /** Bộ phát hiện dòng đã dùng, ví dụ "paddle" hoặc "projection". */
  detector?: string;
  /** true nếu kết quả do bộ mô phỏng tạo ra, không phải model thật. */
  mock?: boolean;
}

export interface OcrRequest {
  file: File;
  mode: OcrMode;
  model: OcrModel;
}

/** Các bước của pipeline nhận dạng đoạn văn, theo slide đề xuất. */
export type PipelineStep = "detect" | "group" | "recognize" | "merge";

export const PIPELINE_STEPS: { id: PipelineStep; label: string }[] = [
  { id: "detect", label: "PP-OCRv6 tìm vùng chữ" },
  { id: "group", label: "Nắn 4 góc & sắp dòng" },
  { id: "recognize", label: "Nhận dạng dòng chữ" },
  { id: "merge", label: "Ghép văn bản NFC" },
];

export const MODEL_OPTIONS: { id: OcrModel; label: string }[] = [
  { id: "crnn", label: "CRNN (CNN + BiLSTM + CTC)" },
  { id: "transformer", label: "CNN + Transformer" },
  { id: "moe_aux_ctc", label: "Transformer + MoE (Auxiliary CTC)" },
  { id: "moe_position_attention", label: "Transformer + MoE (Position Attention)" },
];

export interface StageModelCard {
  /** Khóa duy nhất trong từng giai đoạn. */
  key: string;
  /** Tên model gửi lên API. */
  model: OcrModel;
  /** Checkpoint mode gửi lên API ("printed" = Stage 1 gốc, "handwritten" = Stage 2 full fine-tuned). */
  apiMode: OcrMode;
  title: string;
  subtitle: string;
  /** Huy hiệu ngắn (vd. "Top 1 CER", "Fine-tuned · Ep 45"). */
  badge?: string;
  /** Đánh dấu 2 mô hình tốt nhất được chọn sang Stage 2 / bản refine nổi bật. */
  featured?: boolean;
  /** Chỉ số thực tế từ báo cáo để hỗ trợ thuyết trình. */
  metric: string;
}

export interface StageDefinition {
  id: DemoStage;
  stepNum: number;
  label: string;
  shortLabel: string;
  countLabel: string;
  /** Tóm tắt 1 dòng vai trò của giai đoạn trong mạch thuyết trình. */
  summary: string;
  /** Kiểu chữ tương ứng để lọc/gợi ý mẫu. */
  apiMode: OcrMode;
  accent: "printed" | "handwritten" | "mixed";
  models: StageModelCard[];
}

export const STAGE_DEFINITIONS: StageDefinition[] = [
  {
    id: "printed_s1",
    stepNum: 1,
    label: "Chữ in",
    shortLabel: "Giai đoạn 1 · Chữ in",
    countLabel: "4 mô hình",
    summary: "Đối chuẩn 4 kiến trúc chữ in gốc trên External 25k, chọn 2 mô hình tốt nhất (CRNN & CNN + Transformer) sang Giai đoạn 2.",
    apiMode: "printed",
    accent: "printed",
    models: [
      {
        key: "s1-crnn",
        model: "crnn",
        apiMode: "printed",
        title: "CRNN",
        subtitle: "CNN + BiLSTM + CTC",
        badge: "★ Chọn Stage 2",
        featured: true,
        metric: "CER 6,38% · Top 1",
      },
      {
        key: "s1-transformer",
        model: "transformer",
        apiMode: "printed",
        title: "CNN + Transformer",
        subtitle: "Encoder-Decoder Greedy",
        badge: "★ Chọn Stage 2",
        featured: true,
        metric: "WER 12,78% · EM 76,7%",
      },
      {
        key: "s1-moe-ctc",
        model: "moe_aux_ctc",
        apiMode: "printed",
        title: "Transformer + MoE",
        subtitle: "Auxiliary CTC",
        badge: "Stage 1",
        metric: "CER 9,59% · WER 15,9%",
      },
      {
        key: "s1-moe-pos",
        model: "moe_position_attention",
        apiMode: "printed",
        title: "Transformer + MoE",
        subtitle: "Position Attention",
        badge: "Stage 1",
        metric: "CER 10,53% · WER 17,1%",
      },
    ],
  },
  {
    id: "handwritten_s2",
    stepNum: 2,
    label: "Chữ viết tay",
    shortLabel: "Giai đoạn 2 · Chữ viết tay",
    countLabel: "2 mô hình",
    summary: "Full fine-tune 2 mô hình tốt nhất từ Giai đoạn 1 trên 67.281 dòng chữ viết tay (UIT-HWDB, VietHTR, InkData).",
    apiMode: "handwritten",
    accent: "handwritten",
    models: [
      {
        key: "s2-crnn",
        model: "crnn",
        apiMode: "handwritten",
        title: "CRNN · Fine-tuned",
        subtitle: "Full fine-tune · Epoch 76",
        badge: "Viết tay · Nhẹ",
        featured: true,
        metric: "Macro CER 63,8% → 5,43%",
      },
      {
        key: "s2-transformer",
        model: "transformer",
        apiMode: "handwritten",
        title: "CNN + Transformer · Fine-tuned",
        subtitle: "Full fine-tune · Epoch 45",
        badge: "★ Tốt nhất viết tay",
        featured: true,
        metric: "Macro CER 59,7% → 4,67%",
      },
    ],
  },
  {
    id: "mixed_s2",
    stepNum: 3,
    label: "Hỗn hợp · In & Viết tay",
    shortLabel: "Áp dụng ngược · In + Viết tay",
    countLabel: "2 mô hình refine",
    summary: "Áp dụng ngược 2 mô hình vừa fine-tune cho tài liệu hỗn hợp (vừa chữ in vừa chữ viết tay) hoặc kiểm chứng lại trên chữ in.",
    apiMode: "handwritten",
    accent: "mixed",
    models: [
      {
        key: "s3-crnn",
        model: "crnn",
        apiMode: "handwritten",
        title: "CRNN · Fine-tuned",
        subtitle: "Áp dụng ngược In + Viết tay",
        badge: "Đa miền · Ep 76",
        featured: true,
        metric: "Chữ in 7,12% · Viết tay 5,43%",
      },
      {
        key: "s3-transformer",
        model: "transformer",
        apiMode: "handwritten",
        title: "CNN + Transformer · Fine-tuned",
        subtitle: "Áp dụng ngược In + Viết tay",
        badge: "★ Ổn định đa miền · Ep 45",
        featured: true,
        metric: "Chữ in 8,38% · Viết tay 4,67%",
      },
    ],
  },
];

export interface ModelModeStatus {
  available: boolean;
  /** Lý do chưa dùng được, ví dụ thiếu tệp checkpoint. */
  reason?: string;
  expected_path?: string;
  drive_source?: string;
}

export interface ModelsResponse {
  device: string;
  detector?: string;
  checkpoint_dir: string;
  models: { id: OcrModel; label: string; modes: Record<OcrMode, ModelModeStatus> }[];
}

export const MODE_OPTIONS: { id: OcrMode; label: string }[] = [
  { id: "printed", label: "Chữ in" },
  { id: "handwritten", label: "Chữ viết tay" },
];
