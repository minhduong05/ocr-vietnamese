/**
 * Hợp đồng dữ liệu giữa web và backend OCR (apps/api),
 * kèm cấu hình 3 chế độ tài liệu:
 *   - Chữ in: 4 mô hình chữ in gốc (CRNN, CNN + Transformer, 2 bản MoE)
 *   - Chữ viết tay: 2 mô hình đã full fine-tune (CRNN, CNN + Transformer)
 *   - Hỗn hợp · In & Viết tay: 2 mô hình đã fine-tune + 2 mô hình chữ in gốc để so sánh trực tiếp
 */

export type OcrMode = "printed" | "handwritten";
export type OcrModel = "crnn" | "transformer" | "moe_aux_ctc" | "moe_position_attention";
export type DemoTab = "printed" | "handwritten" | "mixed";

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

/** Các bước của pipeline nhận dạng đoạn văn. */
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

export interface ModelCardSpec {
  /** Khóa duy nhất cho từng thẻ (cho phép cùng kiến trúc xuất hiện bản gốc và bản fine-tuned). */
  key: string;
  /** Tên model gửi lên API. */
  model: OcrModel;
  /** Checkpoint mode gửi lên API ("printed" = chữ in gốc, "handwritten" = full fine-tuned). */
  apiMode: OcrMode;
  title: string;
  subtitle: string;
  /** Huy hiệu ngắn nổi bật (nếu có). */
  badge?: string;
  /** Đánh dấu huy hiệu màu vàng nổi bật. */
  featured?: boolean;
  /** Chỉ số đối chuẩn xác thực từ thư mục reports/. */
  metric: string;
  /** Tooltip giải thích nguồn gốc chỉ số. */
  metricTitle: string;
}

export interface TabDefinition {
  id: DemoTab;
  label: string;
  countLabel: string;
  /** Mô tả ngắn 1 dòng về chế độ hiện tại. */
  summary: string;
  accent: "printed" | "handwritten" | "mixed";
  models: ModelCardSpec[];
}

export const TAB_DEFINITIONS: TabDefinition[] = [
  {
    id: "printed",
    label: "Chữ in",
    countLabel: "4 mô hình",
    summary:
      "So sánh 4 mô hình nhận dạng chữ in gốc (chỉ số đo trên tập độc lập External 25k, dòng all).",
    accent: "printed",
    models: [
      {
        key: "printed-crnn",
        model: "crnn",
        apiMode: "printed",
        title: "CRNN",
        subtitle: "CNN + BiLSTM + CTC · Ep 15",
        badge: "★ CER tốt nhất",
        featured: true,
        metric: "Ext 25k: CER 6,38% · WER 15,09%",
        metricTitle: "External 25k (all, 25.000 dòng): CER 6,38%, WER 15,09%, Exact match 72,21%",
      },
      {
        key: "printed-transformer",
        model: "transformer",
        apiMode: "printed",
        title: "CNN + Transformer",
        subtitle: "Encoder-Decoder Greedy · Ep 14",
        badge: "★ WER tốt nhất",
        featured: true,
        metric: "Ext 25k: CER 8,74% · WER 12,78%",
        metricTitle: "External 25k (all, 25.000 dòng): CER 8,74%, WER 12,78%, Exact match 76,72%",
      },
      {
        key: "printed-moe-ctc",
        model: "moe_aux_ctc",
        apiMode: "printed",
        title: "Transformer + MoE",
        subtitle: "Auxiliary CTC",
        metric: "Ext 25k: CER 9,59% · WER 15,93%",
        metricTitle: "External 25k (all, 25.000 dòng): CER 9,59%, WER 15,93%, Exact match 71,64%",
      },
      {
        key: "printed-moe-pos",
        model: "moe_position_attention",
        apiMode: "printed",
        title: "Transformer + MoE",
        subtitle: "Position Attention",
        metric: "Ext 25k: CER 10,53% · WER 17,05%",
        metricTitle: "External 25k (all, 25.000 dòng): CER 10,53%, WER 17,05%, Exact match 69,68%",
      },
    ],
  },
  {
    id: "handwritten",
    label: "Chữ viết tay",
    countLabel: "2 mô hình",
    summary:
      "Hai mô hình tốt nhất được full fine-tune trên 67.281 dòng chữ viết tay (chỉ số Macro CER trên 7.484 dòng validation).",
    accent: "handwritten",
    models: [
      {
        key: "hw-crnn",
        model: "crnn",
        apiMode: "handwritten",
        title: "CRNN · Fine-tuned",
        subtitle: "Full fine-tune · Epoch 76",
        badge: "Nhẹ · Không lỗi EOS",
        metric: "Val viết tay: Macro CER 63,78% → 5,43%",
        metricTitle:
          "Macro CER trên 3 nguồn validation viết tay (UIT-HWDB 2,54%, VietHTR 5,58%, InkData 8,17%)",
      },
      {
        key: "hw-transformer",
        model: "transformer",
        apiMode: "handwritten",
        title: "CNN + Transformer · Fine-tuned",
        subtitle: "Full fine-tune · Epoch 45",
        badge: "★ Viết tay tốt nhất",
        featured: true,
        metric: "Val viết tay: Macro CER 59,70% → 4,67%",
        metricTitle:
          "Macro CER trên 3 nguồn validation viết tay (UIT-HWDB 1,85%, VietHTR 5,62%, InkData 6,54%)",
      },
    ],
  },
  {
    id: "mixed",
    label: "Hỗn hợp · In & Viết tay",
    countLabel: "4 mô hình",
    summary:
      "Dùng 2 mô hình đã fine-tune cho tài liệu vừa chữ in vừa chữ viết tay, kèm 2 mô hình chữ in gốc để tự so sánh trực tiếp.",
    accent: "mixed",
    models: [
      {
        key: "mix-crnn-ft",
        model: "crnn",
        apiMode: "handwritten",
        title: "CRNN · Fine-tuned",
        subtitle: "Bản đã refine · Epoch 76",
        badge: "★ Fine-tuned",
        featured: true,
        metric: "In 7,12% · Viết tay 5,43%",
        metricTitle: "CER chữ in External 25k (all): 7,12% · Macro CER val viết tay: 5,43%",
      },
      {
        key: "mix-tf-ft",
        model: "transformer",
        apiMode: "handwritten",
        title: "CNN + Transformer · Fine-tuned",
        subtitle: "Bản đã refine · Epoch 45",
        badge: "★ Fine-tuned",
        featured: true,
        metric: "In 8,38% · Viết tay 4,67%",
        metricTitle: "CER chữ in External 25k (all): 8,38% · Macro CER val viết tay: 4,67%",
      },
      {
        key: "mix-crnn-orig",
        model: "crnn",
        apiMode: "printed",
        title: "CRNN · Chữ in gốc",
        subtitle: "Bản ban đầu để so sánh · Ep 15",
        badge: "Chữ in gốc",
        metric: "In 6,38% · Viết tay 63,78%",
        metricTitle: "CER chữ in External 25k (all): 6,38% · Macro CER val viết tay: 63,78%",
      },
      {
        key: "mix-tf-orig",
        model: "transformer",
        apiMode: "printed",
        title: "CNN + Transformer · Chữ in gốc",
        subtitle: "Bản ban đầu để so sánh · Ep 14",
        badge: "Chữ in gốc",
        metric: "In 8,74% · Viết tay 59,70%",
        metricTitle: "CER chữ in External 25k (all): 8,74% · Macro CER val viết tay: 59,70%",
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
