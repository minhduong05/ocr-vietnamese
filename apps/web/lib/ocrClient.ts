import { mockOcr } from "./mockOcr";
import { MODEL_OPTIONS, type ModelsResponse, type OcrRequest, type OcrResponse, type PipelineStep } from "./types";

function normalizeApiUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed || trimmed.toLowerCase() === "mock") return trimmed;
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  const scheme = /^(localhost|127\.0\.0\.1|\[::1\])(?::|\/|$)/i.test(trimmed) ? "http://" : "https://";
  return `${scheme}${trimmed}`;
}

const configured = normalizeApiUrl(process.env.NEXT_PUBLIC_OCR_API_URL ?? "");

/** Đặt NEXT_PUBLIC_OCR_API_URL=mock để chạy chế độ mô phỏng (không cần backend). */
export const IS_MOCK = configured.toLowerCase() === "mock";

/** Mặc định gọi backend FastAPI chạy trên cùng máy. */
export const OCR_API_URL = IS_MOCK ? "" : configured || "http://localhost:8000";

function assertResponse(data: unknown): asserts data is OcrResponse {
  const d = data as OcrResponse;
  if (
    !d ||
    typeof d !== "object" ||
    !d.image ||
    typeof d.image.width !== "number" ||
    !Array.isArray(d.lines) ||
    d.lines.some((l) => typeof l.text !== "string" || !Array.isArray(l.polygon))
  ) {
    throw new Error("Phản hồi của máy chủ OCR không đúng định dạng OcrResponse (xem lib/types.ts).");
  }
}

/** Hỏi backend model nào đã có checkpoint. Chế độ mô phỏng coi mọi model là dùng được. */
export async function fetchModels(): Promise<ModelsResponse> {
  if (IS_MOCK) {
    return {
      device: "trình duyệt",
      detector: "projection",
      checkpoint_dir: "",
      models: MODEL_OPTIONS.map((m) => ({
        id: m.id,
        label: m.label,
        modes: { printed: { available: true }, handwritten: { available: true } },
      })),
    };
  }
  let res: Response;
  try {
    res = await fetch(`${OCR_API_URL}/api/v1/models`, { cache: "no-store" });
  } catch {
    throw new Error(
      `Không kết nối được máy chủ OCR tại ${OCR_API_URL}. Hãy chạy backend: cd apps/api, rồi uvicorn main:app --port 8000.`,
    );
  }
  if (!res.ok) throw new Error(`Máy chủ OCR trả lỗi ${res.status} khi lấy danh sách model.`);
  return (await res.json()) as ModelsResponse;
}

export async function runOcr(
  req: OcrRequest,
  onStep: (step: PipelineStep) => void,
): Promise<OcrResponse> {
  if (IS_MOCK) return mockOcr(req, onStep);

  onStep("detect");
  const body = new FormData();
  body.append("image", req.file);
  body.append("mode", req.mode);
  body.append("model", req.model);

  let res: Response;
  // Backend tách dòng rất nhanh rồi nhận dạng; chuyển bước hiển thị để người dùng thấy tiến trình.
  const toRecognize = setTimeout(() => onStep("recognize"), 250);
  try {
    res = await fetch(`${OCR_API_URL}/api/v1/ocr`, { method: "POST", body });
  } catch {
    clearTimeout(toRecognize);
    throw new Error(
      `Không kết nối được máy chủ OCR tại ${OCR_API_URL}. Kiểm tra backend đã chạy (uvicorn main:app --port 8000) và cho phép CORS.`,
    );
  }
  clearTimeout(toRecognize);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* giữ statusText */
    }
    throw new Error(`Máy chủ OCR trả lỗi ${res.status}: ${detail}`);
  }
  onStep("recognize");
  const data: unknown = await res.json();
  assertResponse(data);
  onStep("merge");
  return data;
}
