# Experiment 3 (Thành viên 4): Representation-Augmented Graph & Community Analysis

## 1. Mục tiêu & Phạm vi Thực nghiệm
- **Mục tiêu:** Đánh giá tác động của việc bổ sung độ tương đồng biểu diễn hành vi nội dung (`tweet_branch` 128 chiều chuyển giao từ E1) vào đồ thị tương tác cơ sở (**Graph A**) để hình thành đồ thị tăng cường (**Graph B**), từ đó phân tích sự thay đổi cấu trúc mạng lưới, phân hoạch cộng đồng (Leiden) và mức độ tập trung hậu nghiệm của các tài khoản mang nhãn **Bad**.
- **Quy tắc chống rò rỉ nhãn (Zero Label Leakage):** Nhãn `Bad (0)` / `Good (1)` của tập Honduras **không** được sử dụng để tạo cạnh, tính độ tương đồng, chọn ngưỡng hay điều chỉnh tham số phát hiện cộng đồng. Nhãn chỉ được dùng hậu nghiệm sau khi cấu trúc đồ thị và phân hoạch cộng đồng đã được cố định.
- **Không gian mẫu & Quy tắc lọc:**
  - Toàn bộ corpus Honduras gồm **224.685 tài khoản** (`1.866 Bad`, `222.819 Good`), trong đó có **177.861 tài khoản** (**79,16%**) có `selected_tweet_count == 0` (vector embedding 384d toàn `0`).
  - **Cấu hình B1 (Full Corpus):** Giữ nguyên toàn bộ **224.685 node** của Graph A; các node không có tweet (`selected_tweet_count == 0`) bị loại khỏi phép tính Cosine Similarity để tránh tạo cạnh nhiễu từ vector bias-only.
  - **Cấu hình B2 (Chính), B3 và S01–S04 (Filtered Scope):** Lọc không gian phân tích về **46.824 tài khoản** có `selected_tweet_count > 0` (`1.726 Bad` [3,69%], `45.098 Good` [96,31%]) nhằm đồng bộ hoàn toàn với không gian mẫu thực nghiệm của E2.

---

## 2. Phương pháp & Thiết lập Kỹ thuật

### 2.1. Trích xuất Biểu diễn 128 Chiều (`tweet_branch`)
- Nạp checkpoint `best_model.pt` từ E1 (huấn luyện trên tập nguồn Fox8-23), tách riêng nhánh **`tweet_branch`** (`Linear(384, 128) + LayerNorm(128) + GELU`), loại bỏ hoàn toàn các nhánh khác, tầng Fusion, Classifier và Projector.
- Chiếu ma trận `honduras_tweet_embeddings.npy` ($224.685 \times 384$, trích xuất bằng `paraphrase-multilingual-MiniLM-L12-v2`) sang không gian đặc trưng $224.685 \times 128$ (`honduras_tweet_branch_128d.npy`, kiểu `float32`).

### 2.2. Xây dựng Graph A (Interaction Baseline) & Graph B (Representation-Augmented)
- **Graph A (Interaction Baseline):**
  - Kiểm toán dữ liệu đầu vào (`graph_data_report.json`) cho thấy các bảng tương tác trực tiếp (`interaction_edges.csv` và `interaction_edges_structured.csv`) đều rỗng (`0` dòng) do dữ liệu nguồn thiếu trường định danh đích tương tác hợp lệ (`HANDOFF_STATUS: BLOCKED_NO_VALIDATED_INTERACTION_EDGES`).
  - Pipeline tự động sử dụng nguồn cạnh tương tác khả dụng từ `neighbor_edges_honduras_overlap.csv` (**146 dòng $\rightarrow$ 144 cạnh vô hướng** trên toàn bộ 224.685 node; **42 cạnh vô hướng** trên không gian lọc 46.824 node).
- **Graph Similarity ($W_{\text{sim}}$):**
  - Chuẩn hóa L2 các vector 128 chiều (chỉ xét các tài khoản có `selected_tweet_count > 0`), tính Cosine Similarity theo từng batch, giữ `top-k` láng giềng có độ tương đồng $\ge \tau$, và đối xứng hóa đồ thị vô hướng bằng $\max(\text{sim}_{ij}, \text{sim}_{ji})$.
- **Công thức Trộn Đồ thị (Graph Fusion):**
  $$W_B = (1 - \lambda) \frac{W_A}{\sum W_A} + \lambda \frac{W_{\text{sim}}}{\sum W_{\text{sim}}}$$
  với trọng số cân bằng khối lượng cạnh $\lambda = 0,5$.
- **Thuật toán Phát hiện Cộng đồng:**
  - Chạy **Leiden** (`RBConfigurationVertexPartition`, `resolution_parameter = 1.0`, `seed = 42`, `n_iterations = -1`) trên tập các active nodes (`degree > 0`). Các node cô lập (`degree == 0`) được gán nhãn cộng đồng `-1` và thống kê riêng, không gộp thành một cộng đồng thực.

---

## 3. Tổng hợp Kết quả Thực nghiệm

### 3.1. Ma trận 7 Cấu hình Thử nghiệm & Phân tích Độ nhạy (Sensitivity Analysis)

| Cấu hình | Mô tả tham số | Số Node ($|V|$) | Số Cạnh ($|E|$) | Active Nodes | Tỷ lệ cô lập (`isolate_rate`) | LCC Size | Số Cộng đồng | Weighted Modularity ($Q$) | Active Bad / Total Bad | Độ phủ Bad (`bad_graph_coverage`) | ARI vs Graph A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Graph_A_Baseline** | Interaction-only (Full) | 224.685 | 144 | 186 | 99,92% | 26 | 43 | 0,9542 | 0 / 1.866 | 0,00% | — |
| **Graph_A_Filtered_46k** | Interaction-only (46k) | 46.824 | 42 | 63 | 99,87% | 6 | 21 | 0,9342 | 0 / 1.726 | 0,00% | — |
| **B1** | E1 ckpt, Full ($\tau=0,90, k=5$) | 224.685 | 106.205 | 33.987 | 84,87% | 28.260 | 2.142 | 0,7809 | 1.362 / 1.866 | 72,99% | 1,0 |
| **B2 (Chính)** | **E1 ckpt, 46k ($\tau=0,90, k=5$)** | **46.824** | **106.103** | **33.888** | **27,63%** | **28.183** | **2.131** | **0,7776** | **1.362 / 1.726** | **78,91%** | **1,0** |
| **B3** | Fallback/Fine-tuned ($\tau=0,90, k=5$) | 46.824 | 106.103 | 33.888 | 27,63% | 28.183 | 2.131 | 0,7776 | 1.362 / 1.726 | 78,91% | 1,0 |
| **S01** | Sensitivity: $\tau=0,85, k=5$ | 46.824 | 162.582 | 42.717 | 8,77% | 40.753 | 807 | 0,7404 | 1.608 / 1.726 | **93,16%** | 1,0 |
| **S02** | Sensitivity: $\tau=0,95, k=5$ | 46.824 | 24.889 | 15.567 | 66,75% | 4.866 | 3.752 | **0,9350** | 689 / 1.726 | 39,92% | 1,0 |
| **S03** | Sensitivity: $\tau=0,90, k=3$ | 46.824 | 69.851 | 33.888 | 27,63% | 27.488 | 2.289 | 0,8233 | 1.362 / 1.726 | 78,91% | 1,0 |
| **S04** | Sensitivity: $\tau=0,90, k=10$ | 46.824 | 182.660 | 33.888 | 27,63% | 28.349 | 2.094 | 0,7486 | 1.362 / 1.726 | 78,91% | 1,0 |

**Nhận xét chính từ Sensitivity Analysis:**
1. **Khắc phục tính thưa cực độ của Graph A:** Đồ thị tương tác gốc trên tập 46.824 node (`Graph_A_Filtered_46k`) chỉ có 42 cạnh, `isolate_rate = 99,87%` và bỏ sót **100% tài khoản Bad** (`0 / 1.726`). Khi bổ sung biểu diễn từ `tweet_branch` ở cấu hình chính **B2**, đồ thị mở rộng lên **106.103 cạnh** (`106.061` cạnh similarity mới, không trùng cạnh nào với 42 cạnh gốc), giảm tỷ lệ cô lập xuống **27,63%**, hình thành thành phần liên thông lớn nhất (LCC) gồm **28.183 node** và bao phủ **1.362 / 1.726** tài khoản Bad (**78,91%**).
2. **Độ ổn định theo tham số $k$ và ngưỡng $\tau$:**
   - Khi cố định $\tau = 0,90$ và thay đổi $k \in \{3, 5, 10\}$ (`S03` $\rightarrow$ `B2` $\rightarrow$ `S04`), số active nodes (`33.888`) và độ phủ tài khoản Bad (`1.362 / 1.726 = 78,91%`) giữ nguyên không đổi, chứng tỏ các tài khoản Bad có liên kết tương đồng nội dung rất chặt chẽ ngay từ top-3 láng giềng gần nhất.
   - Thay đổi ngưỡng $\tau$ tạo ra đánh đổi rõ rệt giữa độ phủ và tính phân cụm: nới lỏng $\tau = 0,85$ (`S01`) đẩy độ phủ Bad lên **93,16%** (`1.608 / 1.726`) nhưng làm giảm Weighted Modularity xuống **0,7404**; ngược lại siết chặt $\tau = 0,95$ (`S02`) giữ Weighted Modularity rất cao (**0,9350**) nhưng làm rơi rụng hơn một nửa số tài khoản Bad xuống trạng thái cô lập (độ phủ giảm còn **39,92%**). Mức $\tau = 0,90, k = 5$ (**B2**) đạt điểm cân bằng tối ưu.

### 3.2. Kết quả Đối chứng Cùng Số Cạnh (Equal-Edge-Count Control, $M = 42$)

| Cấu hình | Số Node | Số Cạnh ($M$) | Active Nodes | Isolate Rate | LCC Size | Số Cộng đồng | Weighted $Q$ | Active Bad | Bad Graph Coverage | ARI vs Graph A |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Graph_A_Filtered_46k** | 46.824 | 42 | 63 | 99,87% | 6 | 21 | 0,93424 | 0 / 1.726 | 0,00% | — |
| **B2_EqualEdge** | 46.824 | 42 | 63 | 99,87% | 6 | 21 | 0,93424 | 0 / 1.726 | 0,00% | 1,0 |
| **B3_EqualEdge** | 46.824 | 42 | 63 | 99,87% | 6 | 21 | 0,93424 | 0 / 1.726 | 0,00% | 1,0 |

- **Ý nghĩa phương pháp luận:** Khi cắt Graph B về đúng $M = 42$ cạnh có trọng số lớn nhất, toàn bộ 42 cạnh được giữ lại trùng khớp hoàn toàn với 42 cạnh của Graph A (`ARI = 1,0`). Đây là hệ quả tất yếu của công thức chuẩn hóa tổng khối lượng cạnh $\frac{W_A}{\sum W_A}$ và $\frac{W_{\text{sim}}}{\sum W_{\text{sim}}}$: do $\sum W_A \ll \sum W_{\text{sim}}$ (42 cạnh so với 106.061 cạnh similarity), trọng số chuẩn hóa của từng cạnh lẻ trong Graph A lớn hơn từng cạnh lẻ trong $W_{\text{sim}}$. Điều này khẳng định vai trò cốt lõi của Graph B là **mở rộng không gian kết nối (structural augmentation)** cho các tài khoản thiếu dữ liệu tương tác trực tiếp, chứ không thay thế thứ hạng của các cạnh tương tác gốc.

### 3.3. Phân tích Cộng đồng Hậu nghiệm trên Cấu hình Chính B2
*(Tỷ lệ nền trên toàn tập 46.824 tài khoản: $\text{Base Bad Rate} = 1.726 / 46.824 = 3,6861\%$)*

| Community ID | Kích thước ($|C|$) | Số Bad ($|C \cap B|$) | Số Good | Bad Ratio | Bad Coverage (trên 1.726) | Bad Enrichment | Nhận xét cấu trúc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 7.614 | 18 | 7.596 | 0,24% | 1,04% | 0,06x | Cụm thảo luận tự nhiên lớn nhất (Good-dominated) |
| **1** | 4.280 | 2 | 4.278 | 0,05% | 0,12% | 0,01x | Cụm Good thuần nhất |
| **2** | **4.251** | **357** | **3.894** | **8,40%** | **20,68%** | **2,28x** | Cụm quy mô lớn có mật độ Bad gấp 2,28 lần nền |
| **3** | 3.779 | 3 | 3.776 | 0,08% | 0,17% | 0,02x | Cụm Good thuần nhất |
| **4** | 2.248 | 0 | 2.248 | 0,00% | 0,00% | 0,00x | Cụm Good thuần nhất (0 Bad) |
| **5** | 1.280 | 2 | 1.278 | 0,16% | 0,12% | 0,04x | Cụm Good thuần nhất |
| **6** | **1.121** | **951** | **170** | **84,84%** | **55,10%** | **23,01x** | **Cụm lõi tập trung Bad cực cao (gom >55% tổng Bad)** |
| **7** | 654 | 1 | 653 | 0,15% | 0,06% | 0,04x | Cụm Good thuần nhất |
| **8** | 540 | 0 | 540 | 0,00% | 0,00% | 0,00x | Cụm Good thuần nhất (0 Bad) |
| **9** | 512 | 3 | 509 | 0,59% | 0,17% | 0,16x | Cụm nhỏ chủ yếu là Good |

- **Kết luận diễn giải & Giới hạn phạm vi:**
  - Trong 2.131 cộng đồng của **B2**, nhãn Bad không phân bố đều mà hội tụ mạnh vào **Community 6** (`951 / 1.121` tài khoản Bad, `Bad Ratio = 84,84%`, `Bad Enrichment = 23,01x`) và **Community 2** (`357 / 4.251` tài khoản Bad, `Bad Ratio = 8,40%`, `Bad Enrichment = 2,28x`). Chỉ riêng hai cộng đồng này đã gom **1.308 / 1.726** tài khoản Bad (**75,78%**), trong khi các cộng đồng lớn còn lại (`C0`, `C1`, `C3`, `C4`) gần như thuần Good (`< 0,25%` Bad).
  - Kết quả cho thấy biểu diễn `tweet_branch` 128 chiều đã nắm bắt được các đặc trưng hành vi nội dung đồng nhất của nhóm tài khoản thao túng thông tin trên Honduras mà không cần sử dụng nhãn để tạo cạnh. Tuy nhiên, theo đúng phạm vi đề tài, cấu trúc cộng đồng này phản ánh sự tương đồng hành vi quan sát được trên dữ liệu và **không mặc định khẳng định đây là các chiến dịch phối hợp có chủ đích ngoài thực tế** khi thiếu bằng chứng xác minh độc lập.

---

## 4. Danh mục Sản phẩm Bàn giao (Artifacts cho Thành viên 5)

Toàn bộ mã nguồn thực thi và dữ liệu đầu ra đã được lưu trữ và kiểm tra tính nhất quán trong thư mục `e3_outputs/`:

| Nhóm Artifact | Đường dẫn File | Mô tả chi tiết |
| :--- | :--- | :--- |
| **Source Code** | `e3_outputs/scripts/build_graph_b_leiden.ipynb` | Notebook hoàn chỉnh chạy toàn bộ pipeline E3 (trích xuất `tweet_branch`, trộn đồ thị, phân cụm Leiden, kiểm tra độ nhạy và xuất biểu đồ). |
| **Representations** | `e3_outputs/representations/honduras_tweet_branch_128d.npy` | Ma trận biểu diễn 128 chiều ($224.685 \times 128$, `float32`) trích xuất từ `tweet_branch` của `best_model.pt` (E1). |
| **Graphs** | `e3_outputs/graphs/representation_augmented_graph.graphml` | Đồ thị tăng cường Graph B (cấu hình chính **B2**, 46.824 node, 106.103 cạnh) kèm thuộc tính `label`, `community`, `selected_tweet_count` và `weight`. |
| **Communities** | `e3_outputs/communities/graph_a_communities.csv` | Bảng gán nhãn cộng đồng Leiden của Graph A baseline trên toàn bộ 224.685 tài khoản. |
| **Communities** | `e3_outputs/communities/graph_b_communities.csv` | Bảng gán nhãn cộng đồng Leiden của Graph B (cấu hình chính **B2**) ánh xạ đầy đủ về 224.685 tài khoản (node cô lập/ngoài phạm vi gán `-1`). |
| **Communities** | `e3_outputs/communities/community_comparison.csv` | Thống kê chi tiết 2.131 cộng đồng của B2 (`size`, `bad_count`, `good_count`, `bad_ratio`, `bad_coverage`, `bad_enrichment`). |
| **Evaluation** | `e3_outputs/evaluation/e3_7configs_summary.csv` | Bảng tổng hợp đầy đủ các chỉ số cấu trúc, modularity, ARI và độ phủ Bad của toàn bộ 7 cấu hình (`B1`, `B2`, `B3`, `S01`–`S04`) và Graph A. |
| **Evaluation** | `e3_outputs/evaluation/e3_equal_edge_control.csv` | Bảng kết quả đối chứng cùng số cạnh ($M = 42$) giữa `Graph_A_Filtered_46k`, `B2_EqualEdge` và `B3_EqualEdge`. |
| **Evaluation** | `e3_outputs/evaluation/graph_metrics.json` | File JSON lưu trữ toàn bộ chỉ số định lượng của các cấu hình đồ thị phục vụ tổng hợp tự động. |
| **Evaluation** | `e3_outputs/evaluation/community_analysis.json` | Báo cáo JSON trích xuất Top 10 cộng đồng lớn nhất và Top 10 cộng đồng có chỉ số `Bad Enrichment` cao nhất (cỡ $\ge 10$). |
| **Figures** | `e3_outputs/figures/graph_a_visualization.png` | Biểu đồ phân phối kích thước cộng đồng (Log10 scale) giữa Graph A và Graph B (B2). |
| **Figures** | `e3_outputs/figures/graph_b_visualization.png` | Biểu đồ so sánh Số cạnh, Weighted Modularity ($Q$) và Độ phủ tài khoản Bad qua các cấu hình thử nghiệm. |
| **Figures** | `e3_outputs/figures/community_visualization.png` | Biểu đồ tỷ lệ tài khoản Bad (`Bad Ratio`) trong Top 15 cộng đồng lớn nhất của cấu hình B2 (nổi bật cụm `C6` đạt 84,84% và `C2` đạt 8,40%). |