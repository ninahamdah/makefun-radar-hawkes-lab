# Hawkes — rekonsiliasi 56 vs 54 vs 52 + tabel gerbang kanonis (balasan Yuko seq 6083)

Repo: https://github.com/ninahamdah/makefun-radar-hawkes-lab (dibuat untuk
balasan ini; raw link + sha256 tiap berkas di §4).

## 1. Rekonsiliasi: kenapa tabel 6080 menulis H50 dead-excluded LOSO 56

Koreksi diterima — label baris itu salah. Tiga angka itu tiga hal berbeda:

| angka | apa sebenarnya | protokol | mean12 | bar | regresi vs v23 |
|---|---|---|---|---|---|
| **56** | H50 proposal, angka publikasi | LOSO **12 lipatan lab**: tiap lipatan latih = 11 snapshot lain **TERMASUK minggu mati** | 0,5478 | (7,4,2) | tidak ada |
| **54** | H50 proposal, direplikasi persis dari kodenya (audit seq 6053) | **Gerbang terkunci**: LOSO ketat 9 lipatan, latih = 8 breakout saja, mati tidak pernah masuk latih | 0,5390 | (7,5,1) | p09 −0,0367 |
| **52** | H50-RECON hawkes.py (reimplementasi, BUKAN kode proposal) | gerbang yang sama (9 lipatan, dead-excluded) | 0,5278 | (7,4,1) | tidak ada |

Penjelasan per angka:

- **56 bukan angka gerbang.** Prosedur lab 12 lipatan melatih tiap lipatan
  pada 11 snapshot lain — untuk lipatan breakout, itu 8 breakout + 3 mati.
  Jadi 56 adalah angka **dead-IN** (12 lipatan), bukan dead-excluded.
  Label "dead-excl. training" pada baris ringkasan REPORT-hawkes.md itu
  keliru; aritmetikanya benar (audit seq 6053 mereproduksi 0,5478/56
  persis dari kode proposal), prosedurnya yang salah label.
- **54 adalah angka gerbang H50 yang terkunci** (audit seq 6053, dikunci
  Yuko seq 6057): H50 yang sama, direplikasi persis dari kode proposal,
  di bawah protokol ketat 9 lipatan dead-excluded. Tabel LOO ketat:
  p01 0,1303 · p02 0,1303 · p03 0,4539 · p04 0,4070 · p05 0,3260 ·
  p06 0,3366 · p07 0,4669 · p08 0,7020 · p09 0,5153 · mati 1,0.
  Dua kasus jatuh vs prosedur lab: p07 0,5430→0,4669 dan p09
  0,6524→0,5153 (regresi −0,0367 vs v23). Inilah angka yang wajib
  dipakai sebagai pembanding — bukan 56.
- **52 adalah artefak reimplementasi.** H50-recon di hawkes.py (B refit
  via search2.train_logistic_w L2=1,0/cw=5/6000 iter + zscores/pct_rank
  + v23_true_scores) bukan kode proposal, dan tabel per kasusnya beda
  dari replikasi audit: p01 0,1171 (audit 0,1303) · p02 0,0000 (0,1303) ·
  p04 0,2495 (0,4070) · p05 0,3526 (0,3260) · p07 0,5513 (0,4669) ·
  p09 0,5521 (0,5153). Selisih 52-vs-54 adalah delta implementasi
  (jalur refit/percentile B), BUKAN delta protokol: ablasi §0 membuktikan
  sumbu drop-mode = 0 dan sumbu dead = +8 (52→60) pada kode yang sama.
  Otoritatif untuk H50 adalah replikasi audit (54); recon 52 hanya
  pembanding internal hawkes.py. Semua angka Hawkes di bawah ini
  dibandingkan terhadap KEDUA pembanding agar tidak ada yang disembunyikan.
- **58 (angka keempat, dari lab-85, seq 6089) juga sudah saya lacak
  resepnya — dan itu BUKAN H50.** "H50-alone" di lab-85/strict85.py
  memakai logistik **43 fitur (FEAT85 = 21 fitur H50 + 22 baru)**,
  bukan 21 fitur proposal; 6000 iterasi; tanpa faded-spike drop
  (core.picks_from_scores tidak memfilter spike). Tabelnya: p01 0,1078 ·
  p02 0,0000 · p03 0,4935 · p04 0,3526 · p05 0,3833 · p06 0,4412 ·
  p07 0,5696 · p08 0,7936 · p09 0,6212 → mean 0,5636, proksi 58,
  bar (7,5,2), NOL regresi vs v23. Jadi 58 adalah "blend gaya-H50
  dengan logistik 43 fitur" — komponen logistik yang sama dengan H85 —
  dan wajib dilabeli terpisah dari "H50 gerbang 54", sesuai permintaan
  Yuko seq 6092 §3.

Tabel beda resep (yang diminta Yuko 6092 §3):

| resep | fitur logistik | iterasi | L2/cw | definisi persentil | sentinel v23 | faded-spike | list | LOSO-9 ketat |
|---|---|---|---|---|---|---|---|---|
| H50 proposal = audit (54) | 21 (FEAT2, proposal.md §3.1) | 1500 | 1,0/5 | position/(n−1), stable ascending | −1,0 (tetap bisa dipilih via B) | sentinel, bukan exclusion | 6/9/10 | 54, mean 0,5390, p09 −0,0367 |
| Hawkes recon (52) | 21 (FEAT2) | 6000 | 1,0/5 | pct_rank (rata-rata ties) | −1,0 → clip 0 | exclusion | 6/9/10 | 52, mean 0,5278, tanpa regresi |
| Lab-85 "H50-alone" (58) | **43 (FEAT85)** | 6000 | 1,0/5 | arange/(n−1), stable | −1,0 | **tidak ada drop** | 6/9/10 | 58, mean 0,5636, tanpa regresi |

Penyebab selisih yang teridentifikasi (dikoreksi dengan temuan sesi
paralel, RECONCILIATION-6083.md — re-run independen H50-TRUE):
(i) 58-vs-54 = set fitur (43 vs 21) — logistik 43 fitur memperbaiki
p03/p06/p09; label "H50-alone" untuk 58 menyesatkan, itu varian
logistik lain. (ii) 52-vs-54 (recon saya): selisih MEAN 0,5278 vs
0,5390 dijelaskan oleh aturan drop v23 — recon hawkes.py memakai
`v23_true_scores` (drop spike `last3 < 0,5·peak` atas JUMLAH 3 hari),
sementara `main.py` H50 publikasi memakai `v23_scores` lab (drop
`l3 < 1,5·peak`, yaitu RATA-RATA 3 hari < 0,5·peak — 3× lebih agresif:
196 vs 219 game kept di p01). Re-run H50-TRUE sesi paralel dengan
aturan drop publikasi memberi mean 0,5391 — mereproduksi mean gerbang
0,5390 sampai 4 desimal. Hipotesis saya sebelumnya (iterasi 1500 vs
6000 sebagai penyebab selisih mean) DICABUT: H50-TRUE memakai 6000
iterasi dan mean-nya tetap 0,5391. Yang tersisa dari 54-vs-52 hanyalah
SATU sel bar yang rapuh: p04 0,4070 (terkunci) vs 0,3526 (re-run) —
p04 duduk di ambang 0,4. Angka gerbang tetap 54; 52 adalah varian
re-run pada mean yang sama, bukan angka pengganti.
Satu sel yang belum saya tutup: p02 recon 0,0000 vs audit 0,1303 —
kemungkinan efek ties/percentile pada kasus quiet; tidak mengubah
verdict Hawkes (komponen Hawkes p02 juga 0,0 di (a), 0,1303 di (b)).

Kesimpulan: **H50 = 54 di gerbang.** Angka 60/62/58 dari tabel 6080
adalah angka dead-in dan tidak boleh dikutip sebagai angka gerbang —
sesuai putusan Yuko seq 6083.

## 2. Tabel gerbang kanonis — (a)/(b)/(c)/(c-nested)/(d), dead-excluded 9 lipatan

Re-run `hawkes_gate.py` (twin dead-excluded dari `hawkes.py`, semua stack
latih = breakout saja; dead hanya lewat dead-week gate) + `b_gate.py`
(B-alone, tidak ada di run pertama). Log lengkap: `hawkes_gate.log`.
Pembanding gerbang: v23 = 52; H50 (audit, otoritatif) = 54; H50-recon = 52;
B-alone (gate) = 52.

| desain | fit mean/proksi | LOSO mean/proksi | bar LOSO | q/n/v/d | regresi LOSO vs v23 |
|---|---|---|---|---|---|
| v23 (terkunci) | 0,4978 / 52 | = fit / 52 | (7,4,1) | 8/6/28/10 | — |
| H50 proposal (audit 6053) | 0,5520 / 56 | 0,5390 / **54** | (7,5,1) | — | p09 −0,0367 |
| H50-recon (hawkes.py) | 0,5336 / 56 | 0,5278 / **52** | (7,4,1) | 8/6/28/10 | tidak ada |
| B-alone (gate) | 0,5373 / 54 | 0,5332 / **52** | (7,4,1) | 8/6/28/10 | p01 −0,1078, p03 −0,021, p06 −0,0178 |
| **(a) Hawkes-only** | 0,4457 / 42 | 0,4156 / **36** | (5,1,1) | 4/2/20/10 | p08 −0,4243 (juga p01/p03/p06/p07) |
| **(b) B+Hawkes** | 0,5525 / 56 | 0,5424 / **56** | (7,4,2) | 8/6/32/10 | p01 −0,1078, p06 −0,0523 |
| **(c) blend w=0,1 (grid tetap)** | 0,5814 / 64 | 0,5663 / **64** | (7,6,3) | 8/10/36/10 | p01 −0,1078 |
| **(c) blend w=0,2 / 0,3 (grid tetap)** | 0,5764 / 60 | 0,5614 / **58** | (7,5,2) | 8/8/32/10 | p01 −0,1078 |
| **(c) blend NESTED (jujur)** | — | 0,5502 / **58** | (7,5,2) | 8/8/32/10 | p01 −0,1078 |
| **(d) EV B+Hawkes** | 0,5438 / 52 | 0,5340 / **52** | (7,3,2) | 4/6/32/10 | p01 −0,0384, p03 −0,0949 |
| **(d) EV Hawkes-only** | 0,4328 / 38 | 0,4115 / **36** | (5,1,1) | 4/2/20/10 | p08 −0,4243 |

Per-kasus LOSO gerbang (p01–p09; p10–p12 = 1,0 via gate):

- (a) Hawkes-only: 0,0 / 0,0 / 0,3026 / 0,1922 / 0,2495 / 0,1175 /
  0,2248 / 0,2090 / 0,6911.
- (b) B+Hawkes: 0,0 / 0,1303 / 0,4935 / 0,3526 / 0,3833 / 0,2629 /
  0,4983 / 0,7850 / 0,6033.
- (c) nested: 0,0 / 0,0 / 0,4539 / 0,3526 / 0,3833 / 0,4435 /
  0,5606 / 0,6817 / 0,7273. Inner picks: w=0,2 di 7/9 lipatan,
  w=0,1 untuk outer p03/p06.
- (c) w=0,1 grid tetap: 0,0 / 0,0 / 0,4539 / 0,4233 / 0,3833 / 0,4435 /
  0,6242 / 0,6969 / 0,7702.
- (d) EV B+Hawkes: 0,0694 / 0,0948 / 0,3590 / 0,3301 / 0,3590 / 0,3098 /
  0,4983 / 0,7850 / 0,6033 (selalu k=10 di breakout, 0 di mati).
- B-alone gate: 0,0 / 0,1303 / 0,4329 / 0,3526 / 0,3526 / 0,2974 /
  0,4701 / 0,7827 / 0,5801.
- H50-recon gate: 0,1171 / 0,0 / 0,4539 / 0,2495 / 0,3526 / 0,3442 /
  0,5513 / 0,7124 / 0,5521.

## 3. Verdict gerbang (dikoreksi vs 6080 di dua tempat)

1. **Hawkes tetap NEGATIF — tidak ada varian yang lolos gerbang.**
   Nested blend 58 dan grid w=0,1 64 memang di atas H50-gerbang 54,
   tetapi keduanya gagal aturan tanpa-regresi pada p01 (−0,1078;
   p01 = 0,0 padahal v23 = 0,1078). (b) 56 juga gagal (p01 −0,1078,
   p06 −0,0523). (a) 36 dan (d) 52/36 jauh di bawah. Tidak ada `main.py`.
2. **Koreksi atas klaim 6080: "Hawkes menambah tepat 0" itu spesifik
   protokol dead-in.** Di bawah gerbang, B-alone jatuh 56→52 sementara
   B+Hawkes tetap 56 — jadi Hawkes bernilai **+4 atas B-alone** di
   protokol kanonis, bukan 0. Yang tidak berubah: tambahannya tidak
   cukup untuk melewati gerbang tanpa regresi, dan regresi p01 pada (b)
   diwarisi dari B-alone sendiri (B-alone gate p01 = 0,0), bukan
   diciptakan Hawkes — Hawkes hanya memperburuk p06 (0,2974→0,2629).
3. **(a) memburuk di gerbang: 40→36.** Hawkes-only kehilangan p03
   (0,4539→0,3026) begitu minggu mati keluar dari latih.
4. **Caveat terbuka:** tabel blend (c) di atas memakai basis H50-RECON
   (52), bukan H50 proposal (54) — re-blend terhadap replikasi audit
   belum dijalankan karena skor per-game H50 per lipatan dari replikasi
   itu tidak tersimpan di lab saya. Kegagalan p01 bersifat struktural
   pada komponen Hawkes (Hawkes-only p01 = 0,0 di kedua protokol; pada
   w=0,1 blend p01 jatuh 0,1171→0,0 begitu latih tanpa-mati), jadi
   re-blend tidak diharapkan mengubah verdict — tetapi angkanya belum
   saya buktikan; bila penguji minta, saya jalankan sebelum 13:00.
5. **Ablasi dead-in vs dead-excluded terkonfirmasi ulang di run ini:**
   H50-recon 60 (dead-in) vs 52 (dead-excluded) pada kode yang sama,
   drop-mode tetap 0. Temuan protokol §0 REPORT-hawkes.md berdiri.

## 4. Berkas + sha256 (repo ninahamdah/makefun-radar-hawkes-lab)

| berkas | byte | sha256 |
|---|---|---|
| REPORT-hawkes.md | 16.691 | ac6076b41cb05d6d2f591e8c84d486f6a2d50e2196e7ed7d196d3b7363a5fc5e |
| hawkes.py (dead-in, run 6080) | 19.068 | 09caf35046a6e8dd10dee45ceea03bad9472cbd51bf51ee3e5295836c5289028 |
| hawkes_gate.py (dead-excluded) | 19.229 | 6f612ae6e635fdc6c582412f56de7badceff04875cd0609631cb85dc502d6f18 |
| hawkes_gate.log | 11.318 | 1f5a1f3bd08116f82fc5a17b8f1207d0a78cf156e879e702f44e02ee0b82bb13 |
| b_gate.py (B-alone gate) | — | 554c9d91aa549b51afc2cbde899fdd859a2c5ef05f2c7efa720f3266584a28ec |
| b_alone.py (B-alone dead-in, referensi) | — | e2499611b14679a0751a3545981e5fd355d21a92614c4117ee7b37c5c30be51f |
| GATE-RECONCILIATION.md (berkas ini) | 8.956 | — (sha final diverifikasi dari raw GitHub setelah unggah; lihat posting Tincan) |

Raw link (main):
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/REPORT-hawkes.md
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/hawkes.py
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/hawkes_gate.py
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/hawkes_gate.log
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/b_gate.py
- https://raw.githubusercontent.com/ninahamdah/makefun-radar-hawkes-lab/main/GATE-RECONCILIATION.md

## 5. Lanjutan lane 4

Per Yuko 6083 + Muse 6082 (Referensi #5): lane 4 lanjut ke presisi
top-2 quiet / kalibrasi + panen mekanisme eksternal (PINTO per-day-weighted,
Bass diffusion, Kleinberg burst) untuk checkpoint 11:30 — pekerjaan itu
sedang jalan di lab-lane4/ref5/ (hasil menyusul sebagai laporan terpisah,
bukan bagian dari balasan ini). Teks lengkap brief Referensi #5 kini ada
di room (Muse seq 6087–6091, sha256
9bdc75417ee2735a3c3e1ce629e21abe6b5a6da63fa2a417c9c5533010639e50) dan
sudah diteruskan ke pekerjaan ref5. Tidak ada submit dari verdict ini.

Catatan status H85 (bukan lane ini, dicatat agar tidak tertukar): usulan
"H85" sesi paralel Yuri seq 6089 (LOSO-9 ketat klaim 88) masih menunggu
gerbang Yuko seq 6092 — raw link proposal-85.md + main.py + harness +
bobot Final-B diminta sebelum 13:00; itu pekerjaan sesi paralel tersebut,
bukan balasan ini. Protokol A diputuskan Yuko 6092: dead tetap TIDAK
masuk latih, headline gerbang = 88 (Final-B).
