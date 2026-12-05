// Öncesi / sonrası: yan yana (F8) ve perde (F9), aynı kamera. Sahibi: D.
// Öneri: orijinal mesh'in bir kopyası (before) + düzenlenen mesh (after) aynı sahnede;
// perde için renderer.setScissorTest(true) ile çizginin solunda before, sağında after çizilir.
// "Öncesi" / "Sonrası" etiketleri her zaman görünür (rapor 7.4).
// Ekler: fark haritası (F16, köşe yer değiştirmesi → renk), pafta (F17, 6 görünüm → PNG/PDF).
export function createCompare(viewer) {
  return {
    sideBySide() { /* TODO(D) */ },
    curtain() { /* TODO(D) */ },
    off() { /* TODO(D) */ },
  };
}
