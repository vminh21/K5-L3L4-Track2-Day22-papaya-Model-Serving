# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Văn Minh · Máy: MacBook Pro Apple M3 Pro, 18 GB RAM hợp nhất, GPU tích hợp (Metal) · Engine + phiên bản: llama.cpp b12977 (llama-server 1.1.1, commit 1579b0254, cài qua Homebrew)
Model: Qwen3-1.7B (BF16 tải từ `unsloth/Qwen3-1.7B-GGUF`, sha256 đã kiểm; Q8_0 và Q4_K_M tự `llama-quantize` từ chính file BF16 đó). Không dùng Qwen3-8B của đề vì nhóm không có file base logits 8B của GV, mà máy 18 GB không tự tính được base từ 8B BF16 (~16 GB). Với 1.7B, base KLD tự tính từ bản BF16 · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng **llama-server (llama.cpp b12977) với Qwen3-1.7B-Q8_0, `-np 4`, `-c 16384`**. Prompt đặt khối system và tool cố định ở đầu, giờ và câu hỏi ở cuối (§2: TTFT 73 ms so với 2709 ms).

- **Knee và goodput:** ở SLO TTFT p95 ≤ 2 s, knee của `-np 4` là **3.184** req/s. Đây là mức cao nhất trong dải đo chính, mà ở đó p95 vẫn chỉ 0,38 s. Goodput đạt 2,64 req/s. So với `-np 2` (knee 2.388) và `-np 1` (knee 1.194).
- **Gate:** Q8_0 qua gate (KLD 0,0006, top-1 98,4 %, 22/30 câu). Q4_K_M nhanh hơn 47 % ở decode nhưng **trượt** cửa 3 (tụt 10 điểm, ngưỡng 5), nên không ship.
- **Lưu ý:** trong 2 lần chạy đầu, lúc máy đang swap nặng, `-np 4` bị sụp (knee 1.194 và 0.796), còn `-np 2` ổn định ở cả 3 lần (knee 1.99–2.388). Vì vậy: nếu máy phục vụ **dùng riêng** thì chọn `-np 4`; nếu máy **dùng chung** với app khác thì chọn `-np 2`.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q8_0 (qua gate; Q4_K_M trượt cửa 3) | `results/quant.json` |
| Số slot (-np) | 4 (máy dùng chung: 2) | `results/sweep.json` |
| Knee dưới SLO (req/s) | 3.184 (`-np 2`: 2.388) | `results/sweep.json` |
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

File `results/sweep.json` (lần chạy 3, lúc 19:00). Model Qwen3-1.7B-Q8_0, 20 request mỗi mức, open-loop Poisson với cùng seed 22 cho mọi mức. Dàn rate chung cho cả ba `-np`: 0,4 → 3,184 req/s. Một request chạy một mình: TTFT 0,07–0,14 s, cả request khoảng 0,7 s (`cache_n` 2.986).

**p95 TTFT (s) theo rate:**

| rate (req/s) | 0.4 | 0.6 | 0.796 | 1.0 | 1.194 | 1.592 | 1.99 | 2.388 | 3.184 |
|---|---|---|---|---|---|---|---|---|---|
| `-np 1` | 0,85 | 1,01 | 1,13 | 1,31 | **1,52** | 2,24 | 4,00 ⚠ | 5,44 ⚠ | – |
| `-np 2` | 0,42 | 0,84 | 0,65 | 0,84 | 1,13 | 1,02 | 1,46 | **1,75** | 3,76 ⚠ |
| `-np 4` | 0,18 | 0,25 | 0,43 | 0,56 | 0,61 | 0,66 | 1,09 | 0,42 | **0,38** |

(⚠ = hàng chờ đang dài ra, không được tính là knee. In đậm = knee.)

| `-np` | Knee (req/s) | Goodput max (req/s) | ITL p50 | ITL p95 |
|---|---|---|---|---|
| 1 | **1.194** | 1,14 | 18–20 ms | 20–26 ms |
| 2 | **2.388** | 1,87 | 19–25 ms | 23–38 ms |
| 4 | **3.184** (mức cao nhất đã đo, chưa vỡ) | 2,64 | 19–36 ms | 26–59 ms |

**Giá của việc thêm slot:** ITL p50 tăng từ 18–20 ms (`-np 1`) lên tối đa 36 ms (`-np 4`). ITL p95 tăng từ 26 ms lên tối đa 59 ms. Cả hai vẫn dưới SLO 100 ms. Mỗi bước decode phải phục vụ nhiều slot cùng lúc nên chậm hơn, nhưng tổng số request xong mỗi giây tăng gấp 2,3 lần. Thêm slot cũng tốn KV: 448 MiB mỗi slot ở `-c 4096` (§1), tức 1.792 MiB cho `-np 4`.

**So với dự đoán** ("`-np 4` thắng, knee 3–4 req/s, ITL 30–40 ms"):
- Lần chạy 3 khớp dự đoán: thứ tự `-np 4` > `-np 2` > `-np 1`, và ITL tối đa 36 ms.
- Nhưng **sweep đã phải chạy 3 lần**, và kết quả `-np 4` **không ổn định**:
  - Lần 1 (17:38, `results/bonus/sweep_run1_np4_spike.json`): knee `-np 4` là 1.194.
  - Lần 2 (17:44, `results/bonus/sweep_run2.json`): knee `-np 4` là 0.796.
  - Trong cả hai lần, giữa chừng một mức rate, thời gian mỗi request nhảy từ ~1,3 s lên ~6 s. Lúc đó `cache_n` vẫn ≈ 2.990 và ITL p50 chỉ 24–45 ms, nên thời gian mất đi không nằm ở prefill hay decode.
  - Lúc đó máy đang swap 11,9 GB (Chrome, Discord, ChatGPT, Zalo, VS Code đang mở). Nghi phạm là áp lực bộ nhớ, nhưng nhóm **chưa chứng minh được**.
  - Bonus `-np 4 --cache-ram 0` (§5) cũng không sụp, nên không phân biệt được nguyên nhân.
  - Đường `-np 4` của lần 1 và 2 chỉ có 3 mức rate. Lần 3 thêm các mức thấp 0,4–1,0 cho **cả ba** `-np`, để mọi đường có đủ mức đo thật.
- `-np 1` và `-np 2` ổn định qua cả 3 lần (knee `-np 1` từ 1.194 đến 1.592, `-np 2` từ 1.99 đến 2.388). Chênh một bậc rate là do p95 của 20 request nằm sát ngưỡng 2 s.

Knee của `-np 4` ở lần 3 chỉ là **chặn dưới**, vì mức cao nhất của dàn rate vẫn chưa vỡ SLO. Bonus §5 đo thêm ở rate cao hơn để tìm điểm vỡ thật.

![Knee](../results/sweep.svg)

## 5 · Bonus (tuỳ chọn, không chấm)

Mọi file nằm trong `results/bonus/`. Mỗi lượt sweep dùng Qwen3-1.7B-Q8_0, cùng dàn rate 0,4 → 3,184 req/s, cùng seed 22 và 20 request mỗi mức, trừ khi có ghi khác. Để chạy các lượt này, nhóm thêm hai cờ `--out` và `--extra` vào `steps/4_sweep.py`. Mặc định của hai cờ giữ nguyên hành vi cũ.

### 5.1 · `-np 8` (`sweep_np8.json`)
- Knee chỉ đạt 1.194, goodput tối đa 2,22 req/s. Cả hai đều thấp hơn `-np 4` (3.184 và 2,64).
- ITL p50 tăng lên 59–64 ms ở 2,4–3,2 req/s, so với 30 ms của `-np 4`.
- Một request chạy một mình đã mất 1,31 s (`-np 4`: 0,69 s).
- Đường p95 răng cưa: mức 1,592 cho 2,28 s, trong khi các mức cao hơn chỉ 0,3–1,4 s. Knee 1.194 vì vậy một phần do may rủi của 20 request.
- Kết luận: trên GPU M3 Pro, **thêm từ 4 lên 8 slot không xong thêm request nào mỗi giây**, chỉ làm mỗi bước decode chậm đi.

### 5.2 · `-np 4` ở rate cao hơn (`sweep_np4_high.json`): điểm vỡ thật
| rate | 3,184 | 3,979 | 4,775 |
|---|---|---|---|
| p95 TTFT | 1,64 s | 2,83 s ⚠ | 6,22 s ⚠ |
| ITL p50 | 34 ms | 35 ms | 42 ms |

- Knee thật của `-np 4` nằm trong khoảng **3,184 đến 3,979 req/s**.
- Lượt này máy đã nóng sau 1 giờ đo: request chạy một mình mất 1,09 s, so với 0,69 s ở lượt chính. Ở cùng mức 3,184, p95 là 1,64 s, so với 0,38 s ở lượt chính.
- Số tuyệt đối vì thế thấp hơn lượt chính, nhưng kết luận "không vượt được 4 req/s" vẫn đứng.

### 5.3 · Giả thuyết prompt cache trong RAM (`sweep_np4_cram0.json`)
- Lượt này chạy `-np 4 --cache-ram 0`, tức tắt prompt cache trong RAM của host (mặc định 8.192 MiB).
- Kết quả: knee 3.184, goodput 2,63 req/s, p95 không vượt 0,66 s. Giống hệt lượt chính, không sụp.
- Vì lượt chính (cache-ram mặc định) cũng không sụp, thí nghiệm này **không xác nhận cũng không bác bỏ** giả thuyết cache-ram gây sụp ở lần 1 và lần 2. Nghi phạm còn lại là áp lực bộ nhớ (swap 11,9 GB) lúc đó.

### 5.4 · KV cache q8_0 (`sweep_kvq8.json`, `kld_kvq8_*.log`)
Lượt này thêm cờ `-ctk q8_0 -ctv q8_0 -fa on`. KV giảm 47 %: 238 so với 448 MiB mỗi slot ở `-c 4096`, xem §1.

| `-np` | Knee KV f16 (lượt chính) | Knee KV q8_0 | Goodput max f16 / q8_0 | ITL p50 q8_0 |
|---|---|---|---|---|
| 1 | 1.194 | 1.592 | 1,14 / 1,37 | 17 ms |
| 2 | 2.388 | 3.184 | 1,87 / 2,28 | 19–21 ms |
| 4 | 3.184 | 3.184 | 2,64 / 2,71 | 18–29 ms |
| 8 | 1.194 (5.1) | 3.184 | 2,22 / 2,73 | 20–34 ms |

- Knee của KV q8_0 không thấp hơn f16 ở bất kỳ `-np` nào. `-np 8` với KV q8_0 không còn răng cưa như 5.1.
- Lý do: flash attention (`-fa on`) đọc ít byte KV hơn mỗi bước.
- Nhưng lượt chính và lượt KV q8_0 chạy ở hai thời điểm khác nhau, và chênh 1 bậc rate nằm trong mức nhiễu đã thấy giữa các lần chạy (§4). Vì vậy chỉ kết luận được là **không thấy KV q8_0 làm chậm đi**.
- Với 1.7B trên máy 18 GB, bộ nhớ KV chưa phải giới hạn, nên lợi ích chính của KV q8_0 (nhét được nhiều slot hoặc context dài hơn) chưa thể hiện ra ở đây.

**Gate cửa 1 khi dùng KV q8_0** (cùng base logits BF16, `-c 512`, 8 chunk):

| Bản | KV | mean KLD | top-1 % | Cửa 1 |
|---|---|---|---|---|
| Qwen3-1.7B-Q8_0 | f16 (§3) | 0.0006 | 98.38 | qua |
| Qwen3-1.7B-Q8_0 | q8_0 | 0.0016 | 97.70 | qua |
| Qwen3-1.7B-Q4_K_M | f16 (§3) | 0.0352 | 87.21 | qua |
| Qwen3-1.7B-Q4_K_M | q8_0 | 0.0351 | 87.06 | qua |

KV q8_0 làm KLD của Q8_0 tăng khoảng 2,7 lần (0,0006 → 0,0016), nhưng vẫn rất xa ngưỡng 0,10. Với Q4_K_M, sai số của KV q8_0 nhỏ hơn hẳn sai số của trọng số, nên KLD gần như không đổi. **Cửa 1 không đổi kết quả.**

### 5.5 · Tải dồn `--burstiness 0.5` (`sweep_burst.json`)
| `-np` | Knee Poisson (lượt chính) | Knee tải dồn | p95 tại 1,99 req/s: Poisson / dồn |
|---|---|---|---|
| 1 | 1.194 | **0.796** | 4,00 / 3,62 s (cả hai vỡ) |
| 2 | 2.388 | 2.388 | 1,46 / 1,89 s |
| 4 | 3.184 | 3.184 | 1,09 / 0,96 s |

- Tải dồn (gamma, hệ số biến thiên lớn hơn Poisson) hại nặng nhất cho `-np 1`: knee giảm 33 %, vì không có slot dự phòng để hấp thụ một cụm request đến cùng lúc.
- Với `-np 2` và `-np 4`, knee giữ nguyên, nhưng p95 sát SLO hơn (`-np 2`: 1,83 s tại 2,388).
- Thêm slot vì thế còn có thêm một giá trị: **chịu được tải dồn**, ngoài throughput.

### 5.6 · Không có prefix cache `--prefix unique` (`sweep_unique.json`)
- Mỗi request một prefix riêng, nên `cache_n` chỉ 7 token. Request chạy một mình đã mất TTFT 2,60–2,97 s, tức **vỡ SLO 2 s ngay cả khi không có tải**.
- Ở mức thấp nhất (0,141 req/s, tự chọn theo thời gian phục vụ), p95 TTFT là 6,9–7,6 s ở cả ba `-np`. Script dừng sau 1 mức.
- **Không có knee** ở bất kỳ `-np` nào: không thể đạt SLO nếu không có prefix cache.
- Đây là cùng bài học với §2, đo ở mức hệ thống: giữ khối system và tool cố định ở đầu prompt là điều kiện bắt buộc, không phải tối ưu thêm.

### 5.7 · Cửa 2: needle-in-a-haystack (`needle.json`, `tools/needle.py`)
**Cách làm:**
- Haystack lấy từ văn bản LogiX, cắt theo câu và đếm token thật bằng `/tokenize` của server.
- Chèn một câu "mã chuyến đặc biệt của xe biển số X là LX-AB-1234" ở độ sâu 10, 50 và 90 %, rồi hỏi lại mã đó.
- Thinking tắt, greedy, `-fa on`, `-c 34816`. Đúng = output chứa nguyên mã.
- Cùng kim và cùng haystack cho cả hai bản.

| Bản | ~16k (15.982 token) | ~32k (32.349 token) | TTFT 16k / 32k |
|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 3/3 | 3/3 | ~22 s / 66–71 s |
| Qwen3-1.7B-Q8_0 | 3/3 | **0/3** | ~22 s / 73–83 s |

**Đọc kết quả:**
- Q8_0 ở 32k thường trả mã gần đúng nhưng sai định dạng (`65-KM-7906` thay vì `LX-KM-7906`, `51YV-2002`), có lần nói "không có thông tin".
- Lượt chạy trước, lúc script còn đặt sai độ dài, thực tế ở 12k và 24k token (`needle_12k_24k.json`). Lượt đó cho kết quả ngược lại: Q8_0 đúng 3/3 ở 24k, Q4_K_M đúng 2/3.
- Với 3 mẫu mỗi ô, **không kết luận được bản quant nào giữ context dài tốt hơn**.
- Kết luận chắc được: ở ~16k, cả hai bản đều đúng 3/3 qua cả hai lượt. Ở 32k, model 1.7B **không đáng tin** bất kể quant.

**Hệ quả:** nếu sản phẩm hứa context 32k, Q8_0 trượt cửa 2. Trợ lý Vận hành chỉ cần khoảng 3k token mỗi lượt, nên nhóm khuyến nghị **giới hạn context ở 16k**. Ở mức đó cửa 2 qua.

Prefill chậm dần theo độ dài: ~720 token/s ở 16k và ~460 token/s ở 32k, so với ~1.100 token/s ở 3k (§2). Attention tăng bậc hai theo độ dài.

### 5.8 · $/1M token tại knee
- **Giá là giả định**, vì deck không có trong repo. Nhóm dùng hai mức:
  - (a) Dùng chính laptop này: ~2.000 USD khấu hao 3 năm cộng điện ~40 W, tức khoảng **0,08 USD/giờ**.
  - (b) Thuê một máy Mac Apple Silicon trên cloud ở mức giả định **1,56 USD/giờ**. Giá tham khảo, nhóm chưa kiểm báo giá thật.
- Công thức: `$/1M token = giá/giờ ÷ (req/s × 3600 × token/req) × 10⁶`.
- Mỗi request có 32 token output và ~3.018 token input. Phần input chủ yếu lấy từ cache: theo §2, mỗi lượt chỉ tính lại ~42 token.

| Cấu hình (`-np 4`, Q8_0) | Thông lượng | (a) 0,08 USD/giờ: output / in+out | (b) 1,56 USD/giờ: output / in+out |
|---|---|---|---|
| Tại knee | 3.184 req/s | 0,22 / 0,0023 USD | 4,25 / 0,045 USD |
| Tại goodput max (đạt SLO) | 2,64 req/s | 0,26 / 0,0028 USD | 5,13 / 0,054 USD |

Con số trung thực nhất là $/1M token **output tại goodput**: 0,26 USD nếu dùng máy sẵn có, 5,13 USD nếu thuê. Đó là số token thật sự đến tay người dùng trong SLO. Con số "in + out" thấp hơn 100 lần, nhưng chỉ nhờ prefix cache. Nếu tính như không có cache (§5.6) thì không đạt được SLO.

## Giới hạn

- **Model 1.7B, không phải 8B của đề.** Nhóm không có base logits 8B, và máy 18 GB không tự tính được từ bản 8B BF16. Với 8B, decode chậm hơn khoảng 4 lần và prefill chậm hơn khoảng 5 lần, nên knee sẽ thấp hơn nhiều. Thứ tự các `-np` và kết quả gate của Q4_K_M cũng có thể khác.
- **Base KLD tự tính** từ Qwen3-1.7B-BF16 trên 8 chunk × 512 token văn bản LogiX tự sinh, tức khoảng 4k token. Tập này nhỏ và hẹp chủ đề, nên mean KLD chỉ dùng để so các bản với nhau, không phải con số tuyệt đối.
- **30 task tiếng Việt chỉ đủ thấy chênh lệch lớn.** Mỗi câu là 3,33 điểm, nên Q8_0 hơn BF16 2 câu là nhiễu. Q4_K_M tụt 3 câu là đủ vượt ngưỡng, nhưng làm lại với tập lớn hơn có thể ra chênh nhỏ hơn.
- **Máy laptop dùng chung, không phải máy phục vụ riêng.**
  - Trong lúc đo, Chrome, Discord, ChatGPT, Zalo và VS Code vẫn mở. Máy có lúc swap 11,9 GB (1,8 triệu pageout).
  - Lần kiểm tra lúc 18:3x cho thấy máy đang chạy pin, nên task 1–3 và hai lần sweep đầu có thể đã đo trên pin. Lượt sweep chính và các lượt bonus từ 18:50 đo khi cắm sạc.
  - Độ lệch chuẩn tg nhỏ (0,1–0,5 t/s trên 5 lần lặp), nhưng giữa các lượt đo, máy nóng dần và app nền làm số thay đổi. Ví dụ: một request chạy một mình mất 0,69 s ở lượt chính, 1,09 s sau 1 giờ đo.
  - Chỉ nên so các số trong cùng một lượt đo.
- **Sweep phải chạy 3 lần** (§4). `-np 4` sụp ở 2 lần đầu mà chưa rõ nguyên nhân. `results/sweep.json` là lần thứ 3. Hai lần đầu giữ nguyên ở `results/bonus/sweep_run1_np4_spike.json` và `sweep_run2.json`, không xoá. Knee `-np 1` dao động giữa 1.194 và 1.592 qua các lần chạy.
- **Sweep:** mỗi mức rate chỉ 20 request, nên p95 thực chất là giá trị lớn thứ 19 trong 20. Đường p95 có thể răng cưa vì may rủi, dù đã dùng cùng một chuỗi đến cho mọi mức. Prompt chỉ có 1 prefix chung và output cố định 32 token, trong khi tải thật có nhiều prefix và output dài ngắn khác nhau.
- **Cửa 2 (context dài) chỉ đo ở mức bonus** (§5.7), với 3 mẫu mỗi ô. Hai lượt cho kết quả trái ngược ở 24k và 32k, nên không đủ để làm gate.
