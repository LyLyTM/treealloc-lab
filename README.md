# treealloc-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **phân bổ
ngân sách lấy mẫu theo cây quyết định**: khi nào phân bổ đều cho mọi
bước quyết định là tối ưu, khi nào nó thua xa, và phân bổ "tỉ lệ với
đóng góp phương sai" thật sự mua được gì.

Lấy cảm hứng từ abstract của *A⁴: Tree-Based Adaptive Action
Anticipation and Allocation for LLM Agent Evolution* (Han Ding và cộng
sự, arXiv:2612.40763, nộp 24/12/2026). Lab chỉ đọc abstract nên
**không tái lập** ba môi trường tương tác hay con số cải thiện tương
đối 11,7% của bài báo; mọi mô hình dưới đây do lab tự hình thức hoá để
kiểm chứng exact các cơ chế mà abstract khẳng định, trong một census
hữu hạn.

## Mô hình

Cây nhị phân sâu `D`, `K = 2^D − 1` nút trong, lá có payoff hữu tỉ,
nút `i` rẽ trái với xác suất `q_i`. Đặt `reach_i` là xác suất tới nút
`i`, `mu_L, mu_R` là payoff trung bình hai cây con, phương sai rẽ
nhánh cục bộ `b_i = q_i(1−q_i)(mu_L − mu_R)^2`. Ước lượng giá trị gốc
từ các mẫu độc lập theo nút để lại sai số phương sai
`c_i/(n_i + alpha)` mỗi nút (`n_i` mẫu phân bổ cho nút `i`, `alpha`
là pseudo-count tiên nghiệm; `alpha = 0` ép `n_i ≥ 1` khi `c_i > 0`).
Hai cách tính ngân sách:

- **local**: mẫu là rollout bắt đầu tại chính nút, sai số ở gốc bị
  nhân `reach_i` nên `c_i = reach_i^2 · b_i`.
- **trajectory**: mẫu là quỹ đạo từ gốc, chỉ một phần `reach_i` đi
  qua nút `i`, nên `c_i = reach_i · b_i` — đúng trọng số phân rã
  phương sai cấp quỹ đạo (`Var(payoff lá) = Σ reach_i·b_i`, đẳng thức
  exact được test).

Chính sách: đều theo nút, đều theo tầng sâu, tỉ lệ với `c_i`, tỉ lệ
với `c_i^p`, greedy biên, DP tối ưu exact, census toàn bộ phân bổ,
pilot hai giai đoạn khi chưa biết `c_i`, chi phí mẫu dị thể, sai số
nút tương quan. Họ payoff: quyết định ở gốc, cặp lá sâu, cộng theo
tầng (trọng số bằng/giảm/tăng), parity, đếm, cây con.

## Phát hiện chính (benchmark 10 bảng)

- **Phân bổ tỉ lệ với đóng góp phương sai = phân bổ đều** (liên tục,
  mọi `c_i > 0`): `n_i ∝ c_i` cho `Σ c_i/n_i = K·Σc/B`, đúng bằng
  đều. Tỉ lệ chỉ thắng khi có nút `c_i = 0`, và thắng đúng hệ số
  `K/K_pos` (số nút có `c_i > 0`). Thứ mua được cải thiện là **căn
  bậc hai**: `n_i ∝ sqrt(c_i)` là tối ưu liên tục
  `(Σ sqrt(c_i))^2/B`; đường cong theo số mũ `p` đối xứng exact
  `p ↔ 1−p` quanh `1/2` (`Var(p) = (Σc_i^p)(Σc_i^{1−p})/B`; ví dụ
  decay `p=0` và `p=1` cùng
  4,5625; `p=1/4` và `p=3/4` cùng 2,2500; tối ưu `p=1/2` là 1,7500),
  và `p ≥ 3/2` thảm hoạ (43,1 tại `p=3/2`, 608,8 tại `p=2`) vì nút
  nhỏ bị bỏ đói. Integer hoá + mức tối thiểu 1 mẫu/nút làm tỉ lệ
  trông khá hơn thực chất ở ngân sách nhỏ (prop/DP = 1,000 tại
  `B=10` nhưng 2,224 tại `B=700` trên họ decay — tiến về giới hạn
  liên tục "không hơn đều").
- **Đều thua tối đa đúng `K` lần, và đạt trần đó**: payoff quyết định
  ở gốc thì chỉ nút gốc có `c_i > 0`, đều/DP `= K` exact mọi sâu
  (3, 7, 15, 31, 63 tại `D=2..6`, `B=4K`). Họ cộng trọng số giảm
  hình học: đều/DP 1,500 → 2,607 → 4,686 → 8,687 → 16,283 theo sâu.
  Nhưng họ cộng trọng số **tăng** gấp đôi mỗi tầng thì mọi `c_i`
  local bằng nhau exact (trọng số tăng triệt tiêu `reach^2` giảm) và
  đều **là** tối ưu — "đóng góp không đều" phụ thuộc cách tính ngân
  sách: cùng họ đó dưới trajectory `c = [1,2,2,4,4,4,4]` và đều thua
  1,043 lần. Parity thì ngược lại: chỉ tầng sâu nhất có `c_i > 0`,
  đều/DP tiến về 2 từ dưới (1,750 tại `D=3`, 1,965 tại `D=6`).
- **Cách tính ngân sách đổi cả phân bổ tối ưu**: additive-eq `B=28`
  tối ưu local là `[10,5,5,2,2,2,2]`, trajectory là `[6,5,5,3,3,3,3]`;
  dùng nhầm hệ số trajectory cho bài toán local tốn 1,9583 so tối ưu
  1,7500 (+11,9%), còn đảo ngược hệ số thì 18,0977 — tệ gấp 4 lần
  đều (4,5625). Ước lượng `c_i = 0` sai một nút là bỏ đói nút đó
  vĩnh viễn: phương sai vô hạn tại `alpha = 0`.
- **Ngân sách nhỏ che giấu mọi khác biệt**: `B = K` (mỗi nút 1 mẫu)
  mọi chính sách trùng nhau exact; decay `B=8` đều vẫn tối ưu,
  `B=10` đều/DP nhảy 1,480, `B=28` là 2,607 rồi ghim ở đó. Pseudo-
  count `alpha` mở khoá ngân sách `B < K` (tối ưu dồn hết vào gốc
  khi `alpha ≥ 1/2, B=3`) nhưng `alpha` lớn làm đều trông tốt giả
  tạo (đều/DP tại `B=28`: 2,607 khi `alpha=0` → 1,810 khi
  `alpha=16`) vì tiên nghiệm đã làm thay phần việc.
- **Đều theo tầng sâu ≠ đều theo nút**: đều theo tầng thắng đều theo
  nút ở họ tập trung nông (root: 0,4286 lần; decay: 0,4936; additive-
  eq: 0,7398 và chạm đúng DP tại `B=42`) nhưng thua ở họ tập trung
  sâu (parity: 1,7500 lần; additive-grow: 1,3061). Baseline "đều"
  trong abstract là đều theo bước quyết định — chọn đơn vị đều đã là
  một quyết định phân bổ.
- **Greedy biên = DP tối ưu khi chi phí mẫu bằng nhau** (hàm tách
  được lồi, lợi ích biên giảm dần; census/test đối chiếu), nhưng
  greedy theo tỉ lệ lợi ích/chi phí **thua** khi chi phí dị thể:
  phản ví dụ exact `c=[14,3,1/2,2,5/2]`, chi phí `[5,1,5,3,6]`,
  `B=25`: greedy 19,0000 so DP 15,0000 (1,2667 lần). Trên họ cây với
  chi phí theo độ sâu greedy vẫn khớp DP — thất bại cần chi phí
  không đơn điệu theo hệ số.
- **Tương quan sai số dịch số mũ tối ưu `1/2 → 1/3`**: khi sai số
  nút tương quan chung `rho`, số mũ `p` tốt nhất trên lưới trượt
  0,55 (`rho=0`) → 0,45 (`rho=1/2`) → 0,35 (`rho=1`); tại `rho=1`
  phương sai là `(Σ sqrt(c_i/n_i))^2` và tối ưu liên tục là
  `n_i ∝ c_i^{1/3}`. Phân bổ căn bậc hai tối ưu cho sai số độc lập
  thua `p=1/3` khi `rho ≥ ~1/2` (4,2423 so 4,0783 tại `rho=1`).
- **Pilot tốn ngân sách thật**: hai giai đoạn pilot đều + plug-in
  greedy (decay, `B=28`, oracle 1,7500, đều 4,5625): pilot 1 mẫu/nút
  với tín hiệu hoàn hảo khôi phục đúng oracle; pilot 2–3 mẫu/nút dù
  tín hiệu hoàn hảo vẫn tệ hơn (1,9345 / 2,3500) vì mẫu pilot bị ép
  đều. Tín hiệu nhiễu lật hệ số ×4/÷4 với xác suất 1/2: pilot 1 cho
  2,0342, vẫn thắng đều xa; lật chắc chắn (`flip=1`) vẫn 2,3294.
  Thích ứng thắng đều ngay cả khi tín hiệu rất nhiễu — nhưng pilot
  càng dày càng ăn mất lợi ích.
- **Census**: decay `B=14` có 1.716 phân bổ khả thi, phương sai
  trung bình 12,2750, đều 9,1250, DP 3,9167 — đều đã tốt hơn phân bổ
  ngẫu nhiên điển hình, tối ưu tốt hơn đều 2,33 lần. Cây ngẫu nhiên
  (payoff lá 0..4, `q ∈ {1/4,1/2,3/4}`, `B=4K`): đều/DP trung bình
  1,890 (`D=3`, max 3,296) và 2,232 (`D=4`, max 4,432); tỉ lệ-với-`c`
  chỉ hụt DP trung bình 7,4% / 12,7% ở quy mô này — nhờ mức tối
  thiểu integer, không phải nhờ cơ chế liên tục.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 -m benchmarks.bench             # 10 bảng, ~17 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài. Số liên tục chứa căn bậc
hai là float và được ghi rõ; mọi thứ còn lại exact `Fraction`.

## English summary

Exact (`Fraction`, standard library only) census of sampling-budget
allocation over a binary decision tree, inspired by the abstract of
arXiv:2612.40763 (abstract only; the paper's environments and 11.7%
improvement are not reproduced). Per-node error coefficients are
derived under two budget accountings (node-local rollouts vs root
trajectories). Findings: allocating proportionally to variance
contribution is exactly as good as uniform in the continuous model
when all coefficients are positive — the square-root allocation is
the optimum; uniform can lose by exactly the node count `K` (root-
decisive payoffs) yet is exactly optimal when growing depth weights
cancel reach decay; the accounting convention flips the optimal
allocation; greedy marginal allocation equals the DP optimum at equal
costs but fails under heterogeneous costs (exact counterexample,
1.2667x); correlated node errors shift the optimal power from 1/2
toward 1/3; a 1-sample-per-node pilot with a perfect signal recovers
the oracle while thicker pilots waste budget even with perfect
signals; a wrongly-zero coefficient estimate starves a node forever
(infinite variance without a prior).

## Giấy phép

MIT.
