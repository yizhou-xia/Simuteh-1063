# Progress Report Pra-UTS SIMUTEH | Rayhan Muhammad Syawal (1063)

1. Masalah dan pengguna: penilaian mutu daun teh oleh petugas sortir kelompok tani; keluaran kelas mutu, persen bercak, dan jumlah bercak.
2. Data citra dan izinnya: 60 citra sintetis (SEED 1063), 3 kelas x 5 kondisi cahaya; rencana akuisisi foto nyata dan izin: ....
3. Rangkaian praproses: {"lebar": 640, "gamma": "auto", "clahe_clip": 1.0, "clahe_tile": 4, "clahe_otomatis": true, "batas_tidak_rata": 0.65, "penapis": "median", "kernel": 3, "sigma": 1.0, "tajam_k": 0.0}
4. Hasil segmentasi: metode mask daun terbaik = Otsu S + dirapikan (rerata IoU 0.993,
   kondisi terburuk kontras_rendah = 0.981);
   rangkaian P7: akurasi kelas 0.967, galat persen bercak 0.197,
   galat jumlah bercak 0.20, IoU bercak 0.784.
5. Umpan balik mitra atas overlay (hasil/p7_overlay_panel.png): ....
6. Risiko dan rencana sesudah UTS: ....
