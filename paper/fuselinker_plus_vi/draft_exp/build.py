import re
src=open("sections_els/07_experiments.tex").read().split("\n")
def L(a,b=None):
    b=b or a
    return "\n".join(src[a-1:b])
def body(n):  # strip leading heading command from a line
    s=src[n-1]
    s=re.sub(r"^\\(sub)*section\{[^}]*\}\s*","",s)
    return s.strip()

prot=L(28)
pop_i=prot.index(" Mọi bảng kèm baseline")
prot=prot[:pop_i]

l153=L(153); l153=l153[l153.index("Cột MRR"):]
l168=L(168); i=l168.index(" Về các lát,"); l168_main=l168[:i]; l168_c2=l168[i+1:]
j=l168_c2.index(" Khác biệt lớn nằm ở"); l168_c2a=l168_c2[:j]; l168_c2b=l168_c2[j+1:]
l173=body(173); k=l173.index(" Khoảng cách lớn nhất ở lát"); l173=l173[:k]
assert l173.startswith(r"\FLpp{} vượt KLaR")

out=[]
A=out.append
A(L(1,3))
A(r"\subsection{Thiết lập thực nghiệm}\label{sec:setup}")
A(r"\subsubsection{Bộ dữ liệu}\label{sec:data}")
A(L(5)); A(""); A(L(7,25)); A("")
A(r"\subsubsection{Giao thức đánh giá}\label{sec:protocol}")
A(prot); A("")
A(r"""\subsubsection{Mô hình so sánh}\label{sec:baselines}
\FLpp{} được so với bốn nhóm mô hình. (i) \emph{Pop}: điểm của ứng viên $e$ cho truy vấn $(h,r,?)$ là số lần $e$ là đuôi của quan hệ $r$ trong $\Etr$ (tương tự cho chiều đầu); Pop không học, không dùng văn bản và được dùng làm mốc sàn. (ii) 10 mô hình KGE/GNN truyền thống: RGCN~\cite{rgcn}, Analogy, ComplEx~\cite{complex}, RotatE~\cite{rotate}, DistMult~\cite{distmult}, TransE~\cite{transe}, RESCAL, ConvE~\cite{conve}, ProjE và TransR; mỗi mô hình dùng cấu hình siêu tham số có MRR valid tốt nhất. (iii) FuseLinker gốc~\cite{fuselinker}, chạy trên cùng phân chia và giao thức với nhúng Poincaré gốc và nhúng tên thực thể gốc của từng bộ mã hóa. (iv) KLaR~\cite{klar} bản mới nhất, nhận bảng góc nhìn B đầy đủ của cùng bộ mã hóa làm đặc trưng văn bản. \FLpp{} nhận cả hai góc nhìn và không dùng Poincaré. Ba mô hình dùng văn bản được chạy với cả ba bộ mã hóa PubMedBERT, BERT Base và Flan-T5 Base.

\subsubsection{Chi tiết cài đặt}
Mọi thí nghiệm chạy trên một GPU NVIDIA RTX 4090 (24~GB) với PyTorch. Mọi mô hình đọc cùng phân chia và cùng từ điển chỉ số thực thể; checkpoint được chọn theo MRR trên valid. Trên KEGG50k, Hetionet\_aligned và SuppKG~v1, mỗi cặp mô hình $\times$ bộ mã hóa (và mỗi KGE) chạy ba hạt giống $\{42,43,44\}$. Trên PrimeKG, mỗi mô hình chạy một hạt giống (42) với ngân sách ngắn: KLaR chạy 600 bước tối ưu (6 epoch $\times$ 100 bước, lô 2\,048), \FLpp{} và KGE chạy 1\,200 bước. Tầng GNN quan hệ của KLaR được viết lại theo kiểu gom thông điệp trước kèm gradient checkpointing, tương đương toán học, để vừa 24~GB trên 6,48 triệu cạnh có hướng; \FLpp{} cũng dùng gradient checkpointing trên bộ này. Siêu tham số đầy đủ ở Mục~\ref{S-supp:hp} của Tài liệu bổ sung.
""")
A(r"""\subsection{Kết quả chính}\label{sec:main}
Bảng~\ref{tab:main} tổng hợp mọi chỉ số trên $c_4$ và các lát $c_1$--$c_3$. Mỗi khối bộ dữ liệu có hai dòng mốc không phụ thuộc bộ mã hóa (Pop và mô hình KGE/GNN có MRR $c_4$ cao nhất), tiếp theo là FuseLinker gốc (trên KEGG50k, Hetionet\_aligned và SuppKG~v1), KLaR và \FLpp{} với từng bộ mã hóa. Hình~\ref{fig:main} tóm tắt MRR $c_4$, và Bảng~\ref{tab:kge_full} so \FLpp{} với cả 10 mô hình KGE/GNN. """+l153)
A(""); A(L(155)); A("")
A(L(43,110)); A(""); A(L(112,150)); A(""); A(L(184,213)); A("")
A(r"\subsubsection{So với FuseLinker gốc và KLaR}")
A(l173); A("")
A(r"\subsubsection{So với Pop và các mô hình KGE/GNN}\label{sec:v2_bench}")
A(body(176)); A("")
A(L(236)); A(""); A(L(238)); A("")
A(r"\paragraph{PrimeKG}\label{sec:primekg} "+L(179)); A("")
A(r"Tóm tắt theo từng bộ dữ liệu:")
A(L(245,248)); A(r"\end{enumerate}"); A("")
A(r"\subsubsection{Phân tích theo Hits@$K$}")
A(L(158)); A("")
for n in (160,162,164,166): A(L(n)); A("")
A(l168_main); A("")
A(r"\subsubsection{Ảnh hưởng của bộ mã hóa}")
A(body(170)); A("")
A(r"\subsection{Dự đoán cho thực thể mới}\label{sec:coldres}")
A(l168_c2a+" "+l168_c2b); A("")
A(L(240)); A("")
A(L(215,233)); A("")
A(L(242)); A("")
it4=L(249); it4=re.sub(r"^\\item \\textbf\{Chiều đáp án mới \$c_\{2a\}\$:\}\s*","",it4)
A(it4[0].upper()+it4[1:]); A("")
A(L(309,310)); A("")
A(L(252,298)); A("")
A(r"\paragraph{Cách đọc Bảng~\ref{tab:abl}} "+L(301)); A("")
A(r"\paragraph{Thành phần có ích} "+body(304)); A("")
A(r"\paragraph{Thành phần không có ích ở cấu hình hiện tại} "+body(307))
open("draft_exp/07_experiments.tex","w").write("\n".join(out)+"\n")
