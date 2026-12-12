"""Hand-written challenge postings (Indonesian + English), clearly synthetic.

They probe the blind spots documented in the README: Indonesian text, newer scam
types (task scams, fees for "medical check-ups"), faked metadata, and legitimate
SMEs that recruit over WhatsApp. They are an illustration and a regression test,
NOT a benchmark: 12 examples written by the authors cannot estimate accuracy.
"""

KTP_TASK_SCAM_DESC = (
    "Dibutuhkan segera! Tanpa pengalaman, kerja dari rumah 1-2 jam sehari, cukup like dan share postingan. "
    "Kirim foto KTP dan nomor rekening ke HR via WhatsApp, bayar biaya pendaftaran Rp150.000 yang akan dikembalikan."
)
ACCOUNTING_DESC = "Mencatat jurnal harian, rekonsiliasi bank, dan menyusun laporan keuangan bulanan."

CHALLENGE_SET = [
    # ------------------------------ scams ------------------------------
    {
        "Probe": "ID task scam (KTP + fee), no logo",
        "Expected": "Scam",
        "title": "Lowongan Admin Online Gaji 5 Juta/Minggu",
        "company_profile": "",
        "description": KTP_TASK_SCAM_DESC,
        "requirements": "Punya HP dan rekening bank. Langsung kerja hari ini!",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_salary": 1,
        "has_questions": 0,
    },
    {
        "Probe": "Same ID task scam + faked logo & profile",
        "Expected": "Scam",
        "title": "Lowongan Admin Online Gaji 5 Juta/Minggu",
        "company_profile": "PT Maju Digital Sejahtera adalah perusahaan pemasaran digital di Jakarta.",
        "description": KTP_TASK_SCAM_DESC,
        "requirements": "Punya HP dan rekening bank. Langsung kerja hari ini!",
        "telecommuting": 1,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 0,
    },
    {
        "Probe": "ID overseas job, 'medical check-up' fee",
        "Expected": "Scam",
        "title": "Rekrutmen Kru Kapal Pesiar Eropa",
        "company_profile": "PT Samudra Karier Internasional, agen penempatan kerja luar negeri resmi.",
        "description": (
            "Gaji mulai USD 2.000 per bulan, tiket dan visa ditanggung perusahaan. Peserta yang lolos wajib "
            "membayar biaya medical check-up sebesar Rp3.500.000 ke rekening panitia sebelum jadwal wawancara."
        ),
        "requirements": "Pria/wanita 20-35 tahun, bisa bahasa Inggris dasar.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 1,
    },
    {
        "Probe": "ID 'admin input data' via Telegram",
        "Expected": "Scam",
        "title": "Admin Input Data Freelance",
        "company_profile": "",
        "description": (
            "Kerja santai bisa disambi kuliah. Penghasilan jutaan per minggu. Daftar lewat Telegram admin kami, "
            "kuota terbatas!"
        ),
        "requirements": "Punya HP Android dan e-wallet aktif.",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_salary": 0,
        "has_questions": 0,
    },
    {
        "Probe": "EN product-rating task scam, faked metadata",
        "Expected": "Scam",
        "title": "Remote Online Product Reviewer",
        "company_profile": "BrightReach Media is a global digital marketing agency serving leading brands.",
        "description": (
            "Rate products online to earn commission from home. Complete simple tasks and earn $150-$400 daily. "
            "Our team will guide you on WhatsApp. A small top-up to unlock premium tasks is refunded with your earnings."
        ),
        "requirements": "Smartphone, 1 hour a day, no experience required.",
        "telecommuting": 1,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 1,
    },
    {
        "Probe": "EN fake-cheque equipment scam",
        "Expected": "Scam",
        "title": "Customer Service Representative (Remote)",
        "company_profile": "Lakeside Health Partners is a healthcare provider network.",
        "description": (
            "After a short chat interview we will send you a check to purchase your home office equipment "
            "from our approved vendor. Please wire the remaining balance to the vendor the same day."
        ),
        "requirements": "Reliable internet connection and a quiet workspace.",
        "telecommuting": 1,
        "has_company_logo": 1,
        "has_salary": 0,
        "has_questions": 0,
    },
    # ------------------------------ legitimate ------------------------------
    {
        "Probe": "ID accounting job, full metadata",
        "Expected": "Legit",
        "title": "Staf Akuntansi",
        "company_profile": "PT Sinar Jaya Abadi adalah distributor alat tulis kantor di Surabaya sejak 2005.",
        "description": ACCOUNTING_DESC,
        "requirements": "S1 Akuntansi, pengalaman 1 tahun, menguasai Excel.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 1,
    },
    {
        "Probe": "Same ID accounting job, no logo/salary/questions",
        "Expected": "Legit",
        "title": "Staf Akuntansi",
        "company_profile": "PT Sinar Jaya Abadi adalah distributor alat tulis kantor di Surabaya sejak 2005.",
        "description": ACCOUNTING_DESC,
        "requirements": "S1 Akuntansi, pengalaman 1 tahun, menguasai Excel.",
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_salary": 0,
        "has_questions": 0,
    },
    {
        "Probe": "ID SME coffee shop recruiting via WhatsApp",
        "Expected": "Legit",
        "title": "Barista Part Time",
        "company_profile": "Kopi Lokal Roastery, kedai kopi spesialti di Bandung.",
        "description": (
            "Menyiapkan minuman kopi dan non-kopi, menjaga kebersihan bar, dan melayani pelanggan dengan ramah. "
            "Kirim CV dan portofolio singkat via WA ke 0812-3456-7890."
        ),
        "requirements": "Minimal SMA/SMK, bisa kerja shift, pengalaman barista menjadi nilai tambah.",
        "telecommuting": 0,
        "has_company_logo": 0,
        "has_salary": 0,
        "has_questions": 0,
    },
    {
        "Probe": "ID graduate program stating it is free",
        "Expected": "Legit",
        "title": "Management Trainee 2027",
        "company_profile": "PT Bank Nusantara Mandiri, bank nasional dengan 300 kantor cabang.",
        "description": (
            "Program pengembangan 12 bulan dengan rotasi di unit bisnis dan operasional. Seluruh proses rekrutmen "
            "tidak dipungut biaya pendaftaran apa pun. Waspada penipuan yang mengatasnamakan perusahaan."
        ),
        "requirements": "S1 semua jurusan, IPK minimal 3,00, usia maksimal 27 tahun.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_salary": 0,
        "has_questions": 1,
    },
    {
        "Probe": "EN junior data analyst",
        "Expected": "Legit",
        "title": "Junior Data Analyst",
        "company_profile": "Nusantara Analytics is a retail analytics firm in Jakarta with 120 employees.",
        "description": (
            "Build SQL queries, maintain weekly dashboards, and work with product managers on retention metrics."
        ),
        "requirements": "Bachelor's degree in Statistics or Computer Science. 1+ year of SQL and Python.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 1,
    },
    {
        "Probe": "EN legit job that warns about fees",
        "Expected": "Legit",
        "title": "Warehouse Associate",
        "company_profile": "Northgate Logistics operates regional distribution centres.",
        "description": (
            "Pick, pack and load customer orders in a safe, team-based environment. We never charge an "
            "application fee and will only contact you from an @northgatelogistics.com address."
        ),
        "requirements": "Able to lift 20 kg and work rotating shifts.",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_salary": 1,
        "has_questions": 0,
    },
]
