// Tema Geçişi
const themeBtn = document.getElementById("themeToggle");
themeBtn.addEventListener("click", () => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    themeBtn.textContent = isDark ? "Koyu Tema" : "Açık Tema";
});

// Sekme Geçişi
document.querySelectorAll(".tab").forEach(btn => {
    btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.tab).classList.add("active");
    });
});

// Hazır Örnek Butonları
document.querySelectorAll("[data-sample]").forEach(btn => {
    btn.addEventListener("click", () => {
        document.getElementById("haberInput").value = btn.dataset.sample;
        analizEt();
    });
});

// Tekil Analiz
async function analizEt() {
    const text = document.getElementById("haberInput").value.trim();
    if (!text) return alert("Lütfen bir haber metni girin.");

    const res = await fetch("/api/tahmin", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (data.hata) return alert(data.hata);

    document.getElementById("bosSonuc").classList.add("hidden");
    document.getElementById("doluSonuc").classList.remove("hidden");

    const duyguBadge = document.getElementById("duyguBadge");
    duyguBadge.textContent = data.duygu_sinifi;
    duyguBadge.className = "badge badge-" + data.duygu_sinifi;

    const guvenlikBadge = document.getElementById("guvenlikBadge");
    guvenlikBadge.textContent = data.icerik_guvenlik.etiket;
    guvenlikBadge.className = "badge badge-" + data.icerik_guvenlik.kod;

    document.getElementById("modelMeta").textContent = "Model: " + data.en_iyi_model;

    const p = data.olasiliklar;
    document.getElementById("barOlumlu").style.width = (p["Olumlu"] || 0) + "%";
    document.getElementById("barNotr").style.width = (p["Nötr"] || 0) + "%";
    document.getElementById("barOlumsuz").style.width = (p["Olumsuz"] || 0) + "%";
    document.getElementById("pctOlumlu").textContent = "%" + (p["Olumlu"] || 0).toFixed(1);
    document.getElementById("pctNotr").textContent = "%" + (p["Nötr"] || 0).toFixed(1);
    document.getElementById("pctOlumsuz").textContent = "%" + (p["Olumsuz"] || 0).toFixed(1);

    // Alan Dışı (Out-of-Domain) Uyarısı
    const alanBox = document.getElementById("alanUyariBox");
    if (data.alan_uyarisi && data.alan_uyarisi.uyari_var) {
        alanBox.textContent = data.alan_uyarisi.mesaj;
        alanBox.classList.remove("hidden");
    } else {
        alanBox.classList.add("hidden");
    }

    const gDetay = document.getElementById("guvenlikDetay");
    if (data.icerik_guvenlik.kod === "hassas") {
        gDetay.textContent = "Tespit edilen hassas ifadeler: " + data.icerik_guvenlik.tetikleyiciler.join(", ");
        gDetay.classList.remove("hidden");
    } else {
        gDetay.classList.add("hidden");
    }

    document.getElementById("temizMetin").textContent = data.temizlenmis_metin || "-";

    // 3 Model Kıyaslama Kartları
    const kiyasCard = document.getElementById("kiyaslamaCard");
    const kiyasGrid = document.getElementById("kiyaslamaGrid");
    kiyasGrid.innerHTML = "";
    if (data.model_kiyaslama && data.model_kiyaslama.length > 0) {
        data.model_kiyaslama.forEach(m => {
            const div = document.createElement("div");
            div.className = "model-mini";
            div.innerHTML = `
                <div class="title">${m.isim}</div>
                <div style="margin-bottom:6px;"><span class="badge badge-${m.tahmin}">${m.tahmin}</span></div>
                <div class="meta-pill">Test Macro-F1: ${m.f1_macro.toFixed(4)}</div>
            `;
            kiyasGrid.appendChild(div);
        });
        kiyasCard.classList.remove("hidden");
    }
}

document.getElementById("btnAnaliz").addEventListener("click", analizEt);

// Toplu Analiz
document.getElementById("btnTopluOrnek").addEventListener("click", () => {
    document.getElementById("topluInput").value = [
        "Şirketin yıllık net kârı beklentilerin üzerinde artış gösterdi.",
        "Fabrikada üretim durdu, borç krizi derinleşti ve zarar büyüdü.",
        "2026 yılı olağan genel kurul toplantısı takvimi KAP'ta yayımlandı.",
        "Bölgedeki silahlı çatışma ve saldırı sonrası güvenlik alarmı verildi."
    ].join("\n");
});

document.getElementById("btnToplu").addEventListener("click", async () => {
    const raw = document.getElementById("topluInput").value.trim();
    if (!raw) return alert("Lütfen en az bir haber satırı girin.");
    const texts = raw.split("\n").map(s => s.trim()).filter(Boolean);

    const res = await fetch("/api/toplu-tahmin", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texts })
    });
    const data = await res.json();
    if (data.hata) return alert(data.hata);

    const oz = data.ozet;
    document.getElementById("topluOzet").innerHTML = `
        <div class="kpi"><div class="label">Toplam Haber</div><div class="val">${data.toplam}</div></div>
        <div class="kpi"><div class="label">Olumlu</div><div class="val" style="color:#16a34a">${oz["Olumlu"]}</div></div>
        <div class="kpi"><div class="label">Nötr</div><div class="val" style="color:#6366f1">${oz["Nötr"]}</div></div>
        <div class="kpi"><div class="label">Olumsuz</div><div class="val" style="color:#dc2626">${oz["Olumsuz"]}</div></div>
        <div class="kpi"><div class="label">+18 Hassas</div><div class="val" style="color:#ea580c">${oz["hassas"]}</div></div>
    `;

    const tbody = document.getElementById("topluTbody");
    tbody.innerHTML = "";
    data.sonuclar.forEach(item => {
        const alanNotu = item.alan_uyarisi_var
            ? '<span class="meta-pill" style="color:#fdba74;">Alan dışı</span>'
            : '<span class="meta-pill" style="color:#4ade80;">Finans</span>';
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td>${item.metin}</td>
            <td><span class="badge badge-${item.duygu_sinifi}">${item.duygu_sinifi}</span></td>
            <td>%${item.guven_skoru.toFixed(1)}</td>
            <td><span class="badge badge-${item.guvenlik_kod}">${item.guvenlik_etiket}</span></td>
            <td>${alanNotu}</td>
        `;
        tbody.appendChild(tr);
    });
    document.getElementById("topluSonuc").classList.remove("hidden");
});

// Canlı API Test
document.getElementById("btnApiTest").addEventListener("click", async () => {
    let payload;
    try {
        payload = JSON.parse(document.getElementById("apiInput").value);
    } catch (e) {
        return alert("Geçerli bir JSON formatı girin.");
    }
    const res = await fetch("/api/tahmin", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    });
    const data = await res.json();
    document.getElementById("apiOutput").textContent = JSON.stringify(data, null, 2);
});

// Metrik ve Rapor Yükleme
async function verileriYukle() {
    const res = await fetch("/api/metrikler");
    const m = await res.json();
    if (m.eda) {
        const e = m.eda;
        document.getElementById("edaKpiRow").innerHTML = `
            <div class="kpi"><div class="label">Ham Kayıt</div><div class="val">${e.ham_kayit}</div></div>
            <div class="kpi"><div class="label">Temiz Kayıt</div><div class="val">${e.temiz_kayit}</div></div>
            <div class="kpi"><div class="label">Kurtarılan Olumsuz</div><div class="val">${e.celiski_olumsuz_kurtarilan || 0}</div></div>
            <div class="kpi"><div class="label">Silinen Mükerrer / Çelişki</div><div class="val">${(e.mukerrer_silinen || 0) + (e.celiski_silinen || 0)}</div></div>
            <div class="kpi"><div class="label">Ort. Kelime Sayısı</div><div class="val">${e.ortalama_kelime}</div></div>
        `;
    }

    const modelBody = document.getElementById("modelTbody");
    modelBody.innerHTML = "";
    (m.modeller || []).forEach(mod => {
        const isBest = mod.key === m.en_iyi_model_key;
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td><strong>${mod.model_adi}</strong> ${isBest ? '<span class="badge badge-Olumlu">En İyi</span>' : ""}</td>
            <td>${mod.accuracy.toFixed(4)}</td>
            <td><strong>${mod.f1_macro.toFixed(4)}</strong></td>
            <td>${mod.f1_weighted.toFixed(4)}</td>
            <td>${mod.olumsuz_recall.toFixed(4)}</td>
            <td>${mod.cv_f1_macro.toFixed(4)}</td>
            <td>${mod.overfitting_farki.toFixed(4)}</td>
        `;
        modelBody.appendChild(tr);
    });

    const hataBody = document.getElementById("hataTbody");
    hataBody.innerHTML = "";
    (m.hata_analizi_ornekleri || []).forEach(h => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
            <td>${h.metin}...</td>
            <td><span class="badge badge-${h.gercek}">${h.gercek}</span></td>
            <td><span class="badge badge-${h.tahmin}">${h.tahmin}</span></td>
        `;
        hataBody.appendChild(tr);
    });

    const rRes = await fetch("/api/rapor");
    const rData = await rRes.json();
    document.getElementById("raporBox").textContent = rData.icerik;
}

verileriYukle();