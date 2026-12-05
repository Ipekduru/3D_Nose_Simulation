// Öncesi / sonrası: yan yana (F8) ve perde (F9), aynı kamera. Çizimi viewer.js yapar (scissor ile iki geçiş).
// "Öncesi" / "Sonrası" etiketleri arayüzde her zaman görünür (rapor 7.4).
// Ekler (D): fark haritası (F16, köşe yer değiştirmesi → renk), pafta (F17, 6 görünüm → PNG/PDF).
export function createCompare(viewer) {
  return {
    sideBySide() { viewer.setMode('split'); },
    curtain(x = 0.5) { viewer.setMode('curtain'); viewer.setCurtain(x); },
    off() { viewer.setMode('single'); },
    setCurtain(x) { viewer.setCurtain(x); },
  };
}
