# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: [điền tên, 1–3 người] · Máy: MacBook Pro Apple M3 Pro, 18 GB RAM hợp nhất, GPU tích hợp (Metal) · Engine + phiên bản: llama.cpp b12977 (llama-server 1.1.1, commit 1579b0254, cài qua Homebrew)
Model: Qwen3-1.7B (BF16 tải từ `unsloth/Qwen3-1.7B-GGUF`, sha256 đã kiểm; Q8_0 và Q4_K_M tự `llama-quantize` từ chính file BF16 đó). Không dùng Qwen3-8B của đề vì nhóm không có file base logits 8B của GV, mà máy 18 GB không tự tính được base từ 8B BF16 (~16 GB). Với 1.7B, base KLD tự tính từ bản BF16 · Ngày đo: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | commit trước khi chạy `4_sweep.py` |

## 1 · KV calculator

Công thức (attention chuẩn, GQA): **bytes/token = 2 (K và V) × num_hidden_layers × num_key_value_heads × head_dim × bytes/phần tử**. Với KV f16, bytes/phần tử là 2. Các tham số đọc từ `data/configs/*.json` bằng `servekit/kv.py`.

| Config | layers | kv_heads | head_dim | bytes/token (f16) | KiB/token | MiB ở `-c 4096` | MiB ở 32k |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 112 | 448 | 3.584 |
| **Qwen3-1.7B** | 28 | 8 | 128 | 114.688 | 112 | 448 | 3.584 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 144 | 576 | 4.608 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 144 | 576 | 4.608 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 160 | 640 | 5.120 |

0.6B và 1.7B tốn KV bằng nhau. Hai model khác nhau ở hidden_size (1.024 so với 2.048) và intermediate_size (3.072 so với 6.144), nhưng giống hệt nhau ở số layer, số KV head và head_dim. KV chỉ phụ thuộc ba tham số này, không phụ thuộc cỡ model. 4B và 8B cũng vậy.

**Đối chiếu với llama-server** (Qwen3-1.7B-BF16, `-c 4096 -np 1 -v`). Đọc dòng `llama_kv_cache: size = …`, lấy lần in thứ hai. Lần in đầu là lượt thử "fit", luôn 0,00 MiB.

| Kiểu KV | Cờ | Tính (MiB) | Server báo (MiB) | K / V (MiB) | Lệch |
|---|---|---|---|---|---|
| f16 | `-ctk f16 -ctv f16` | 448,00 | 448,00 | 224 / 224 | 0 % |
| q8_0 | `-ctk q8_0 -ctv q8_0 -fa on` | 238,00 | 238,00 | 119 / 119 | 0 % |
| q4_0 | `-ctk q4_0 -ctv q4_0 -fa on` | 126,00 | 126,00 | 63 / 63 | 0 % |

Lệch 0 %, vì những lý do sau:
- Qwen3 dense là attention chuẩn (GQA). Không có sliding window, không có layer tuyến tính hay hybrid, cũng không có MLA, nên công thức áp dụng nguyên cho cả 28 layer.
- Server cấp phát đúng 4096 cell cho `-c 4096`, không làm tròn lên.
- Với KV lượng tử hoá, bytes/phần tử theo kích thước block của ggml:
  - q8_0: 34 byte / 32 giá trị = 1,0625 byte → 448 × 1,0625 / 2 = 238 MiB.
  - q4_0: 18 byte / 32 giá trị = 0,5625 byte → 126 MiB.

KV q8_0 giảm 47 % bộ nhớ so với f16, q4_0 giảm 72 %. Cả hai cần `-fa on`: thiếu flash attention thì llama.cpp không lượng tử hoá được V cache.

Hệ quả cho việc phục vụ: mỗi slot của task 4 dùng `-c 4096`, nên `-np 4` tốn 1.792 MiB KV f16 (448 × 4). Trên máy 18 GB, bộ nhớ KV không phải là giới hạn với model 1.7B. Giới hạn nằm ở sức tính, xem §4.

## 2 · Thứ tự prompt

### Dự đoán (viết trước khi đo, 08/12/2026)

Thiết lập: Qwen3-1.7B-Q4_K_M, `-np 1`, 20 lượt mỗi biến thể. Prompt ≈ 3.032 token, gồm system và luật (894 token), 18 tool schema, giờ hiện tại và câu hỏi. Mỗi lượt chỉ sinh 8 token, nên TTFT gần như bằng thời gian prefill phần không lấy được từ cache.

- **A (khối cố định ở đầu, giờ và câu hỏi ở cuối), reuse 0:**
  - Từ lượt 2 trở đi, gần như toàn bộ phần đầu nằm sẵn trong cache của slot.
  - Dự đoán `cache_n` ≈ 2.950–3.000 token, `prompt_n` chỉ vài chục token (giờ và câu hỏi).
  - TTFT trung vị **dưới 150 ms**.
- **B (giờ ở đầu), reuse 0:**
  - Token giờ đổi mỗi lượt và nằm ở ngay đầu prompt. Prefix cache khớp theo tiền tố, nên khớp tới token giờ là dừng.
  - Dự đoán `cache_n` chỉ vài chục token (`<|im_start|>system` và vài token trước giờ), `prompt_n` ≈ 3.000.
  - TTFT bằng một lượt prefill lạnh 3k token. Với 1.7B trên GPU M3 Pro, ước prefill ~1.000–1.500 token/s, tức **khoảng 2–3 s**.
  - B chậm hơn A **khoảng 15–30 lần**.
- **B, `--cache-reuse 256`:**
  - Trực giác ban đầu: reuse tìm lại được các đoạn ≥ 256 token phía sau giờ (khối luật, tool schema), nên cứu được phần lớn.
  - README lại nói vòng reuse ở b12977 chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt. Token giờ trong B là token *mới chèn vào*, không phải token *bị bỏ bớt*, nên sẽ chặn mọi khớp phía sau.
  - Nhóm dự đoán **reuse 256 không cứu được B**: `cache_n` vẫn chỉ vài chục, TTFT xấp xỉ B reuse 0, có thể chậm hơn một chút vì tốn thêm vòng dò.
- **Trim demo (tuỳ chọn):** khi prompt mới chỉ *bỏ bớt* một đoạn đầu, reuse sẽ có tác dụng. Dự đoán TTFT giảm từ vài giây xuống dưới 150 ms.

Nhóm sẽ đọc `timings.cache_n` và `timings.prompt_n` của từng lượt để kiểm chứng, không chỉ nhìn TTFT.

### Kết quả đo

Qwen3-1.7B-Q4_K_M, `-np 1`, `--n-predict 8`, 20 lượt mỗi biến thể (`results/prompt_order.json`):

| Biến thể | TTFT trung vị | TTFT min–max (lượt 2–20) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---|---|---|---|
| A · reuse 0 | **73 ms** | 70–80 ms | 42,5 | 2.990 |
| B · reuse 0 | **2709 ms** | 2654–2750 ms | 3.018,5 | 14 |
| B · reuse 256 | **2654 ms** | 2641–3351 ms | 3.018,5 | 14 |

**Đọc `cache_n` và `prompt_n`:**
- **A:** mỗi lượt lấy 2.990 token từ cache và chỉ tính lại khoảng 42 token (giờ và câu hỏi).
- **B (cả hai biến thể):** chỉ lấy được 14 token từ cache, tức các token đứng trước giờ. Hơn 3.000 token còn lại phải prefill lại từ đầu.
- **Tốc độ prefill lạnh:** khoảng 3.018 token / 2,7 s ≈ 1.110 token/s trên GPU M3 Pro.
- **Kết quả:** B chậm hơn A khoảng **37 lần** (2709 / 73).

**So với dự đoán:**
- *Đúng:* A dưới 150 ms. B mất 2–3 s, và `cache_n` của B chỉ vài chục token.
- *Đúng:* `--cache-reuse 256` **không** cứu được B: `cache_n` vẫn 14, `prompt_n` vẫn khoảng 3.018. TTFT trung vị 2654 so với 2709 ms chỉ là nhiễu (lượt chậm nhất 3351 ms), không phải hiệu ứng của cache. Lý do: trong b12977, vòng reuse chỉ bỏ qua token thừa nằm trong cache, không bỏ qua token mới của prompt. Token giờ trong B là token mới ở vị trí đầu, nên chặn mọi khớp phía sau.
- *Sai:* tỉ lệ B/A là 37 lần chứ không phải 15–30 lần. Nhóm ước đúng tốc độ prefill (~1.100 token/s), nhưng ước A chậm hơn thực tế: 42 token cộng 8 token decode chỉ mất 73 ms.

**Trim demo (tuỳ chọn):** prompt mới *bỏ bớt* một ghi chú ở đầu thay vì đổi một token.

| `--cache-reuse` | Request | TTFT | `prompt_n` | `cache_n` |
|---|---|---|---|---|
| 0 | cũ: có ghi chú ở đầu | 2946 ms | 3.052 | 0 |
| 0 | mới: bỏ ghi chú | 2636 ms | 3.000 | 3 |
| 256 | cũ: có ghi chú ở đầu | 2655 ms | 3.052 | 0 |
| 256 | mới: bỏ ghi chú | **119 ms** | 1 | 3.002 |

Khi prompt chỉ bỏ bớt một đoạn, reuse 256 dịch được các đoạn ≥ 256 token còn lại trong cache. TTFT giảm từ 2636 xuống 119 ms, đúng như dự đoán. Bài học cho Trợ lý Vận hành: **mọi thứ thay đổi theo lượt (giờ, câu hỏi) phải nằm ở cuối prompt.** `--cache-reuse` chỉ giúp khi cắt bớt lịch sử, không thay được việc đặt khối cố định ở đầu.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 17:31:59, commit `fd57ec6`, trước khi đo lúc 17:33:22):
- Cửa 1: mean KLD ≤ 0,10 và trùng token đầu ≥ 85 %.
- Cửa 3: điểm tiếng Việt tụt ≤ 5 điểm % so với BF16, tức tối đa 1/30 câu.

Lý do: model 1.7B và văn bản KLD tự sinh nên ngưỡng cửa 1 nới hơn ví dụ của đề (0,05 / 90 %). Cửa 3 là cửa đo việc thật, nên giữ chặt.

Base logits tự tính từ Qwen3-1.7B-BF16 (`llama-perplexity --kl-divergence-base`, `-c 512`, 8 chunk). Mọi bản đo cùng `-c` và cùng số chunk. Tốc độ đo bằng `llama-bench` pp512 / tg128, lặp 5 lần, ghi mean ± stddev. Điểm tiếng Việt là 30 task, greedy, so với bản lớn nhất (BF16).

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | KLD p99 | top-1 % | PPL / base | VN /30 | Tụt so BF16 | Cửa 1 | Cửa 3 | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 96.6 ± 0.5 | 1306 ± 6 | 0.0352 | 0.393 | 87.21 | 1.012 | 17 | **10,0 điểm** | qua | **trượt** | **trượt** |
| Qwen3-1.7B-Q8_0 | 1.71 | 65.9 ± 0.1 | 1360 ± 5 | 0.0006 | 0.006 | 98.38 | 1.002 | 22 | −6,7 (hơn BF16) | qua | qua | **qua** |
| Qwen3-1.7B-BF16 | 3.21 | 37.3 ± 0.2 | 1415 ± 4 | 0 (base) | 0.00004 | 100.00 | 1.001 | 20 | 0 (tham chiếu) | qua | qua | qua |

**Quant tăng tốc decode, không tăng tốc prefill.**
- *Decode (tg128):* 37,3 → 65,9 → 96,6 t/s, tức Q8_0 nhanh gấp 1,77 lần và Q4_K_M gấp 2,59 lần so với BF16. Decode bị giới hạn bởi băng thông bộ nhớ: mỗi token phải đọc lại toàn bộ trọng số, nên file nhỏ hơn thì nhanh hơn gần tỉ lệ với kích thước.
- *Prefill (pp512):* 1415 → 1360 → 1306 t/s, nghĩa là bản quant còn chậm hơn BF16 khoảng 4–8 %. Prefill bị giới hạn bởi sức tính (nhân ma trận theo lô), và bản quant còn phải giải nén trọng số. Chênh này lớn hơn nhiều so với độ lệch chuẩn (4–6 t/s), nên là chênh thật, không phải nhiễu.
- Hệ quả cho Trợ lý Vận hành: prompt 3k token đã nằm trong cache (§2), nên phần lớn thời gian của mỗi lượt là decode. Quant có giúp, nhưng chỉ khi qua được gate.

**Gate:**
- Q4_K_M qua cửa 1: KLD 0,035 ≤ 0,10 và top-1 87,2 % ≥ 85 %.
- Nhưng Q4_K_M **trượt cửa 3**: chỉ được 17/30 câu so với 20/30 của BF16, tụt 10 điểm, gấp đôi ngưỡng 5 điểm. Cửa 1 cho thấy phân phối gần với BF16, nhưng đuôi KLD (p99 0,39) đủ để đổi đáp án ở các câu tiếng Việt cần chính xác.
- Q8_0 gần như không khác BF16: KLD 0,0006, top-1 98,4 %.
- Q8_0 được 22/30, hơn BF16 2 câu. Đây là nhiễu của 30 câu greedy, không có nghĩa Q8_0 "giỏi hơn".
- **Kết luận: không ship Q4_K_M dù nó nhanh hơn Q8_0 47 % ở decode. Bản khuyến nghị là Qwen3-1.7B-Q8_0.**

![Quant ladder](../results/quant.svg)

## 4 · Knee

### SLO và dự đoán (viết trước khi đo, 08/12/2026)

**SLO:** TTFT p95 ≤ 2 s và ITL ≤ 100 ms, theo mặc định của đề. Trợ lý trả lời tài xế đang lái xe nên chữ đầu phải hiện trong 2 s. 100 ms/token vẫn nhanh hơn tốc độ đọc.

**Thiết lập:**
- Model: Qwen3-1.7B-Q8_0, là bản rẻ nhất qua gate ở §3. Q4_K_M trượt nên không đo.
- Tải: open-loop Poisson, 20 request mỗi mức, cùng seed 22 cho mọi mức.
- Mỗi request: prompt ~3k token với prefix chung đã warm-up vào mọi slot, sinh 32 token (`ignore_eos`).
- `-c = 4096 × -np`, đo ở `-np` 1, 2, 4.

**Dự đoán:**
- Prefix đã nằm trong cache, nên mỗi request chủ yếu là decode 32 token ở ~60 t/s, tức khoảng 0,6 s. Một slot phục vụ được ~1,5 req/s.
- GPU M3 Pro lớn hơn M4 Air của GV, nên nhóm đoán còn dư sức tính cho decode theo lô. **`-np 4` sẽ cho knee cao nhất, khoảng 3–4 req/s.** `-np 2` đứng thứ hai, `-np 1` thấp nhất (~1,5–2 req/s).
- Cái giá của việc thêm slot là ITL tăng từ ~15 ms (`-np 1`) lên ~30–40 ms (`-np 4`), vẫn dưới SLO 100 ms.

### Kết quả đo

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, ITL khi thêm slot, so với dự đoán.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
