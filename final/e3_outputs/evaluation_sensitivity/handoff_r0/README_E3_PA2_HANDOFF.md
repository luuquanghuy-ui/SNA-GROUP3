# E3 — PA2: Representation-based Community Analysis

**Trạng thái:** PASS cho B2, S01–S04 và R0 (kiểm tra độc lập artifact). B1 chỉ dùng kết quả lịch sử; B3 bị chặn do thiếu checkpoint E1 retrained. R0 đã hoàn thành và được QA độc lập. Không sử dụng các kết quả graph fusion cũ làm kết quả PA2.

## 1. Phạm vi, câu hỏi nghiên cứu và phương pháp

RQ3 đề xuất: Biểu diễn nội dung chuyển giao từ E1 hình thành các cộng đồng tương đồng như thế nào trên Honduras, các cộng đồng tập trung nhãn Bad ra sao kết quả khác gì so với embedding MiniLM gốc và nhạy như thế nào với ngưỡng cosine và top-k?

H3 đề xuất (thăm dò): Các cộng đồng tương đồng biểu diễn có thể tập trung tài khoản mang nhãn Bad không đồng đều; cấu trúc và phân hoạch có thể thay đổi theo ngưỡng và top-k. Không xem cộng đồng là bằng chứng xác nhận chiến dịch phối hợp.

Graph A chỉ là audit tính khả thi: không có cạnh tương tác trực tiếp được xác minh; không dùng neighbor overlap làm baseline. Graph B là đồ thị vô hướng similarity-only: MiniLM 384d → E1 tweet_branch 128d (B2/S01–S04); R0 dùng trực tiếp MiniLM 384d, cùng k=5, τ=0,90 và Leiden như B2; lọc `selected_tweet_count > 0` trước khi tìm láng giềng, loại self-loop, giữ top-k và cosine ≥ ngưỡng, gộp hai chiều bằng max cosine, không lambda. Leiden RBConfiguration, resolution=1, seed=42, n_iterations=-1 trên active nodes. Isolate được gán -1 để lưu trữ, không được tính thành một cộng đồng. Nhãn Honduras Bad=0/Good=1 dùng hậu nghiệm theo thiết kế, không chọn cấu hình theo nhãn.

Tổng 224.685 tài khoản (1.866 Bad, 222.819 Good); 46.824 có tweet hợp lệ (1.726 Bad, 45.098 Good), 177.861 thiếu tweet. Giữ cùng toàn bộ node ở mỗi graph; chỉ nhóm hợp lệ được tạo cạnh. Tỷ lệ Bad nền toàn bộ 0,83%, tập hợp lệ 3,69%. B2 được đặt trước làm cấu hình chính (k=5, τ=0,90).

## 2. Kết quả thực nghiệm đã kiểm chứng

| Config | k | τ | Edges | Active | LCC | Communities | Largest community | Weighted Q | Unweighted Q | Isolate eligible | Bad coverage all | Bad coverage eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B2 | 5 | 0.90 | 106,061 | 33,874 | 28,164 | 2,131 | 3,308 | 0.8176 | 0.8159 | 27.66% | 72.99% | 78.91% |
| S01 | 5 | 0.85 | 162,540 | 42,713 | 40,749 | 817 | 5,374 | 0.7844 | 0.7823 | 8.78% | 86.17% | 93.16% |
| S02 | 5 | 0.95 | 24,847 | 15,512 | 4,856 | 3,738 | 1,214 | 0.9433 | 0.9418 | 66.87% | 36.92% | 39.92% |
| S03 | 3 | 0.90 | 69,809 | 33,874 | 27,469 | 2,295 | 2,655 | 0.8566 | 0.8548 | 27.66% | 72.99% | 78.91% |
| S04 | 10 | 0.90 | 182,618 | 33,874 | 28,330 | 2,090 | 4,413 | 0.7813 | 0.7797 | 27.66% | 72.99% | 78.91% |

B2 có 190.811 isolate trên toàn bộ universe (84,92%), trong đó 12.950 thuộc cohort hợp lệ (27,66%). Bad Coverage = số Bad có cạnh / số Bad trong cohort tương ứng, không phải recall của bộ phân loại.

### Sensitivity

- Threshold: từ 0,85 → 0,95 (k=5), số cạnh giảm từ 162.540 xuống 24.847; coverage eligible giảm 93,16% → 39,92%, weighted Q tăng 0,7844 → 0,9433. Q cao không đồng nghĩa với phát hiện Bad tốt hơn; graph thưa và phân mảnh hơn.
- Top-k: từ 3 → 10 (τ=0,90), số cạnh tăng 69.809 → 182.618 nhưng active set và active Bad giữ nguyên. Phân hoạch thay đổi; không khẳng định B2 tối ưu.

### Community stability

| Cặp | Active chung | Jaccard | ARI active chung | ARI toàn bộ (singleton) | ARI eligible (singleton) |
|---|---:|---:|---:|---:|---:|
| B2–S01 | 33,874 | 0.7931 | 0.4564 | 0.3758 | 0.3531 |
| B2–S02 | 15,512 | 0.4579 | 0.3351 | 0.0654 | 0.0633 |
| B2–S03 | 33,874 | 1.0000 | 0.5229 | 0.5431 | 0.5330 |
| B2–S04 | 33,874 | 1.0000 | 0.5122 | 0.5402 | 0.5262 |

ARI tính theo account_id, không theo thứ tự ngẫu nhiên của CSV. Với ARI toàn bộ/eligible, mỗi isolate là một singleton riêng. ARI active chung là chỉ số chính; số node chung khác nhau giữa cặp threshold nên cần diễn giải cùng Jaccard. B2–S03/S04 có Jaccard=1 nhưng ARI khoảng 0,51–0,52.

### Community profile B2

| Community | Size | Bad | Good | Bad ratio | Enrichment eligible | Coverage eligible |
|---|---:|---:|---:|---:|---:|---:|
| C10 | 1,099 | 949 | 150 | 86.35% | 23.43x | 54.98% |
| C13 | 468 | 302 | 166 | 64.53% | 17.51x | 17.50% |

Hai cộng đồng chứa 1.251 Bad, tương đương 72,48% số Bad hợp lệ và 67,04% số Bad toàn bộ. Đây là mô tả hậu nghiệm của hai cụm nổi bật theo số lượng Bad, không phải kết quả dự đoán hoặc kiểm định ý nghĩa thống kê; ID chỉ có ý nghĩa trong lần chạy. Cụm nhỏ có thể có ratio/enrichment cao hơn.

### Representation baseline R0 — kết quả bổ sung đã xác minh

| Metric | R0 — MiniLM 384d | B2 — E1 128d |
|---|---:|---:|
| Edges | 25,857 | 106,061 |
| Active nodes | 15,706 | 33,874 |
| Eligible isolate rate | 66.46% | 27.66% |
| LCC | 2,422 | 28,164 |
| Communities | 4,072 | 2,131 |
| Largest community | 1,603 | 3,308 |
| Weighted Q | 0.945816 | 0.817630 |
| Unweighted Q | 0.942481 | 0.815910 |
| Active Bad | 396 | 1,362 |
| Bad coverage all | 21.22% | 72.99% |
| Bad coverage eligible | 22.94% | 78.91% |

B2 có số cạnh gấp 4,10 lần và active Bad gấp 3,44 lần R0; coverage eligible tăng 55,97 điểm phần trăm. R0 có modularity cao hơn và một số cộng đồng nhỏ giàu Bad hơn. Hai cộng đồng chứa nhiều Bad nhất ở R0 (C6, C9) gồm 317 Bad/331 thành viên (95,77% Bad), bao phủ 18,37% Bad hợp lệ; ở B2 (C10, C13) gồm 1.251 Bad/1.567 thành viên (79,83% Bad), bao phủ 72,48% Bad hợp lệ. Đây là mô tả hậu nghiệm, không phải dự đoán hoặc bằng chứng phối hợp.

B2–R0: active chung 15.509, active hợp 34.071, Jaccard 0,455197, ARI active chung 0,438419, ARI toàn bộ singleton 0,083782, ARI eligible singleton 0,081415. Hai graph có 18.451 cạnh chung. Kết quả cho thấy thay đổi representation ảnh hưởng đến cả tập node active và phân hoạch. Không diễn giải ARI là tỷ lệ tài khoản được phân cụm đúng.

**Giới hạn đối chứng:** cùng cosine threshold không đồng nghĩa cùng mật độ cạnh. R0 có 25.857 cạnh, S02 (E1 128d, τ=0,95) có 24.847 cạnh — chênh lệch 1.010 cạnh (~3,91% so với R0). So sánh thăm dò ở quy mô cạnh gần nhau: S02 có 689 active Bad (39,92% coverage eligible) so với R0 396 (22,94%); Q lần lượt 0,9433 và 0,9458. Đây không phải đối chứng matched-edge chính xác và không loại trừ ảnh hưởng phân bố cosine, tập node active, hay cấu trúc cạnh. Nếu cần kiểm soát mật độ chặt chẽ, xác định cùng M không dựa vào nhãn, lấy M cạnh similarity mạnh nhất từ mỗi graph ứng viên đủ lớn, chạy lại Leiden và đánh giá hậu nghiệm. Không dùng neighbor.

## 3. Audit lịch sử và giới hạn

- B1 lịch sử: 889.290/995.347 (89,34%) cạnh nối tài khoản thiếu tweet, representation của 177.861 tài khoản này giống nhau. Không coi so sánh với B2 mới là đối chứng cùng pipeline vì backend và cách dựng graph khác nhau.
- B3: BLOCKED_MISSING_RETRAINED_E1. Không fallback và không đưa vào kết luận độ nhạy checkpoint.
- R0 đã chạy: kết luận giới hạn ở cùng k và threshold; khác biệt mật độ cạnh chưa được kiểm soát hoàn toàn. S02 là đối chiếu thăm dò gần mật độ, không phải exact matched-edge.
- Tie ở biên top-10 được ghi nhận trên 2.502 hàng B2 và 2.560 hàng R0; backend và cách xử lý tie phải được cố định, không khẳng định tái lập tuyệt đối giữa thiết bị/phiên bản.
- Chỉ một seed Leiden; chưa đánh giá biến thiên theo seed.
- Không suy ra chiến dịch phối hợp, quan hệ tương tác thực, causal effect hoặc hiệu năng phân loại từ graph similarity. Không kết luận E1 vượt trội phổ quát hay đo được tác động nhân quả; cần đối chứng mật độ nếu muốn phân biệt ảnh hưởng representation với độ thưa.

## 4. QA độc lập

Đã đọc edges và community assignments của sáu config, tính lại số node/cạnh/active/isolate, LCC, số cộng đồng, weighted/unweighted modularity, community sizes, label counts, coverage, enrichment, ARI, Jaccard và quan hệ bao hàm edge sets. Kiểm tra endpoint, self-loop, cạnh trùng, ngưỡng trọng số, và không có endpoint thiếu tweet: PASS. Đối chiếu account ID, nhãn và tweet eligibility với metadata gốc. Các file edges, assignments, community metrics của B2/S01–S04 giống byte-for-byte so với lần Phase 4 trước (15 file). Chưa tái chạy tìm kiếm cosine/Leiden end-to-end trong bước QA này, nên không chứng minh mọi cạnh là đúng top-k hoặc toàn bộ quá trình không dùng nhãn chỉ bằng artifact.

## 5. Tài liệu và bàn giao

- `graph_metrics.csv`: bảng kết quả đầy đủ, giữ status B1/B3.
- `ari_comparison.csv`: kết quả stability và status chưa có.
- `B2_community_metrics.csv`, `R0_community_metrics.csv`, `S02_community_metrics.csv`: profile đầy đủ; các bảng `R0_vs_B2_*` là đối chiếu representation.
- `independent_graph_qa.csv`, `independent_ari_qa.csv`: bảng QA tính lại.
- `input_audit.json`, `validation_report.json`: báo cáo gốc của lần chạy.
- `figures/`: 4 hình gốc, biểu đồ ARI và 6 hình so sánh R0–B2.

Nguồn chính: E3_PA2_R0_Results.zip và E3_PA2_Phase4_R0.ipynb, lần chạy 20261209_160143_R0; đối chiếu E3_PA2_Phase4_Results.zip; không thay thế các artifact gốc hoặc ghi đè audit Graph A.
