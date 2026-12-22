"""
sound_engine.py - Düşük Gecikmeli Ses Sentezleme ve Oynatma Motoru
------------------------------------------------------------------
Bu modül dışarıdan hazır ses dosyası indirme zorunluluğunu ortadan kaldırır.
13 piyano notasını, 6 bateri sesini, 4 darbuka tınısını ve 8 arp telini
(Karplus-Strong tel senteziyle) NumPy kullanarak matematiksel olarak üretip
WAV dosyası olarak kaydeder, açılışta RAM'e yükler ve Pygame mixer
(buffer=512, 32 kanal) ile gecikmesiz olarak çalar.
"""

import os
import wave
import numpy as np
import pygame


class SoundEngine:
    """
    Air Studio Ses Motoru.
    - Eksik WAV dosyalarını fiziksel/harmonik ses senteziyle otomatik oluşturur.
    - Tüm sesleri açılışta RAM'e yükleyerek disk okuma gecikmesini sıfıra indirir.
    - 32 eşzamanlı kanal sayesinde akor ve hızlı ardışık davul vuruşlarını kesmeden oynatır.
    """

    # 1 Oktavlık (C4 - C5) piyano notalarının standart eşit tamperaman frekansları (Hz)
    PIANO_NOTES = {
        "C4": 261.63,   # Do
        "C#4": 277.18,  # Do Diyez
        "D4": 293.66,   # Re
        "D#4": 311.13,  # Re Diyez
        "E4": 329.63,   # Mi
        "F4": 349.23,   # Fa
        "F#4": 369.99,  # Fa Diyez
        "G4": 392.00,   # Sol
        "G#4": 415.30,  # Sol Diyez
        "A4": 440.00,   # La (Standart akort referansı)
        "A#4": 466.16,  # La Diyez
        "B4": 493.88,   # Si
        "C5": 523.25,   # İnce Do
    }

    # 6 Bateri + 4 Darbuka olmak üzere toplam 10 vurmalı çalgı sesi
    DRUM_NAMES = [
        "Kick", "Snare", "HiHat", "Crash", "HighTom", "LowTom",
        "DarbukaDum", "DarbukaTek", "DarbukaKa", "DarbukaSlap",
    ]

    # 8 Telli Konser Arpı notaları (1 Oktav: C4 - C5, Karplus-Strong tel sentezi)
    HARP_NOTES = {
        "Harp_C4": 261.63,  # Do
        "Harp_D4": 293.66,  # Re
        "Harp_E4": 329.63,  # Mi
        "Harp_F4": 349.23,  # Fa
        "Harp_G4": 392.00,  # Sol
        "Harp_A4": 440.00,  # La
        "Harp_B4": 493.88,  # Si
        "Harp_C5": 523.25,  # İnce Do
    }

    def __init__(self, assets_dir: str = "assets/sounds", sample_rate: int = 44100):
        self.assets_dir = assets_dir
        self.sample_rate = sample_rate  # CD kalitesi: saniyede 44.100 örnek
        os.makedirs(self.assets_dir, exist_ok=True)

        # Milisaniyelik tepki süresi için düşük ses tamponu (buffer=512) ile mixer başlat
        pygame.mixer.pre_init(frequency=self.sample_rate, size=-16, channels=2, buffer=512)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(32)  # Polifonik (aynı anda 32 ses üst üste) desteği

        # Eksik WAV dosyalarını oluştur ve tamamını RAM'deki sözlüklere yükle
        self._ensure_sound_files()
        self.piano_sounds = {}
        self.drum_sounds = {}
        self.string_sounds = {}
        self._load_sounds()

    def _save_wav(self, filepath: str, signal: np.ndarray):
        """[-1.0, 1.0] aralığındaki NumPy ses dizisini stereo 16-bit PCM WAV dosyasına yazar."""
        signal = np.clip(signal, -1.0, 1.0)
        pcm16 = (signal * 32767).astype(np.int16)  # 16-bit işaretli tam sayı dönüşümü
        # Tek kanallı (mono) sinyali sol ve sağ hoparlöre kopyalayarak stereo oluştur
        stereo = np.column_stack((pcm16, pcm16)).flatten()

        with wave.open(filepath, "w") as wav_file:
            wav_file.setnchannels(2)              # 2 kanal (Stereo)
            wav_file.setsampwidth(2)              # 16-bit = 2 bayt
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(stereo.tobytes())

    def _synthesize_piano_note(self, freq: float, duration: float = 0.85) -> np.ndarray:
        """
        Temel frekans + ilk 4 harmonik ve üstel sönümlenme (ADSR benzeri zarf)
        kullanarak doğal tınılı piyano notası sentezler.
        """
        t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)

        # Temel sinüs dalgası (1f) + azalan genlikli üst harmonikler (2f, 3f, 4f)
        wave_signal = (
            1.00 * np.sin(2 * np.pi * freq * t)
            + 0.40 * np.sin(2 * np.pi * (freq * 2) * t)
            + 0.15 * np.sin(2 * np.pi * (freq * 3) * t)
            + 0.05 * np.sin(2 * np.pi * (freq * 4) * t)
        )

        # 10 ms hızlı atak (tıklama/çıtırtı sesini önler) + üstel sönümlenme (decay)
        attack_samples = int(0.01 * self.sample_rate)
        attack = np.linspace(0.0, 1.0, attack_samples)
        decay = np.exp(-4.5 * t)
        envelope = decay.copy()
        envelope[:attack_samples] *= attack

        signal = wave_signal * envelope
        return signal / np.max(np.abs(signal)) * 0.85

    def _synthesize_drum(self, drum_type: str) -> np.ndarray:
        """
        Bateri ve Darbuka seslerini fiziksel modele dayalı (frekans kayması,
        üst harmonikler ve kısa beyaz gürültü zarflarıyla) matematiksel olarak üretir.
        """
        rng = np.random.default_rng(42)  # Her çalıştırmada tutarlı ses için sabit tohum (seed)

        if drum_type == "Kick":
            duration = 0.35
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Frekansı 180 Hz'den 55 Hz'e hızla düşen bas vuruş + laptop hoparlörü için 2. harmonik
            freq_sweep = 55 + 125 * np.exp(-22 * t)
            phase = 2 * np.pi * np.cumsum(freq_sweep) / self.sample_rate
            punch = rng.uniform(-0.5, 0.5, len(t)) * np.exp(-65 * t)  # Tokmak ilk darbe sesi
            signal = (np.sin(phase) + 0.65 * np.sin(2 * phase) + punch) * np.exp(-8.5 * t)

        elif drum_type == "Snare":
            duration = 0.30
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Trampet gövde tonu (180 Hz) + alt tel şıngırtısı için beyaz gürültü (white noise)
            body = np.sin(2 * np.pi * 180 * t) * np.exp(-18 * t)
            noise = rng.uniform(-1.0, 1.0, len(t)) * np.exp(-12 * t)
            signal = 0.45 * body + 0.75 * noise

        elif drum_type == "HiHat":
            duration = 0.15
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Kapalı zil için çok hızlı sönen yüksek frekanslı metalik gürültü
            noise = rng.uniform(-1.0, 1.0, len(t))
            metallic = np.sin(2 * np.pi * 6500 * t) + np.sin(2 * np.pi * 9200 * t)
            envelope = np.exp(-35 * t)
            signal = (0.7 * noise * metallic) * envelope

        elif drum_type == "HighTom":
            duration = 0.34
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Yüksek Tom (260 Hz -> 145 Hz) + laptop hoparlöründe net duyulması için 2. harmonik
            freq_sweep = 145 + 115 * np.exp(-20 * t)
            phase = 2 * np.pi * np.cumsum(freq_sweep) / self.sample_rate
            attack = rng.uniform(-0.4, 0.4, len(t)) * np.exp(-55 * t)
            signal = (np.sin(phase) + 0.60 * np.sin(2 * phase) + attack) * np.exp(-7.5 * t)

        elif drum_type == "LowTom":
            duration = 0.38
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Derin Tom (195 Hz -> 105 Hz) + 2. ve 3. harmoniklerle gür bas gövdesi
            freq_sweep = 105 + 90 * np.exp(-18 * t)
            phase = 2 * np.pi * np.cumsum(freq_sweep) / self.sample_rate
            attack = rng.uniform(-0.4, 0.4, len(t)) * np.exp(-55 * t)
            signal = (np.sin(phase) + 0.65 * np.sin(2 * phase) + 0.30 * np.sin(3 * phase) + attack) * np.exp(-6.8 * t)

        elif drum_type == "DarbukaDum":
            duration = 0.42
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Darbuka DÜM: Derin ve yankılı gövde bası (195 Hz -> 95 Hz) + harmonikler
            freq_sweep = 95 + 100 * np.exp(-26 * t)
            phase = 2 * np.pi * np.cumsum(freq_sweep) / self.sample_rate
            slap_attack = rng.uniform(-0.35, 0.35, len(t)) * np.exp(-75 * t)
            signal = (
                1.00 * np.sin(phase)
                + 0.55 * np.sin(2.0 * phase)
                + 0.22 * np.sin(3.0 * phase)
                + slap_attack
            ) * np.exp(-5.8 * t)

        elif drum_type == "DarbukaTek":
            duration = 0.22
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Darbuka TEK: Parlak, keskin sağ kenar tınısı (510/890/1480 Hz zar titreşim modları)
            rim_modes = (
                0.75 * np.sin(2 * np.pi * 510 * t)
                + 0.55 * np.sin(2 * np.pi * 890 * t)
                + 0.35 * np.sin(2 * np.pi * 1480 * t)
            ) * np.exp(-18 * t)
            snap = rng.uniform(-1.0, 1.0, len(t)) * np.exp(-48 * t)
            signal = rim_modes + 0.50 * snap

        elif drum_type == "DarbukaKa":
            duration = 0.17
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Darbuka KA: Daha ince ve hızlı sönen sol kenar ritim vuruşu
            rim_modes = (
                0.70 * np.sin(2 * np.pi * 640 * t)
                + 0.50 * np.sin(2 * np.pi * 1120 * t)
                + 0.30 * np.sin(2 * np.pi * 1820 * t)
            ) * np.exp(-24 * t)
            snap = rng.uniform(-1.0, 1.0, len(t)) * np.exp(-58 * t)
            signal = rim_modes + 0.45 * snap

        elif drum_type == "DarbukaSlap":
            duration = 0.20
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            # Darbuka SLAP / TOK: Merkeze sert vuruşta çıkan tok şaplak tınısı
            pop = (
                0.85 * np.sin(2 * np.pi * 340 * t)
                + 0.55 * np.sin(2 * np.pi * 980 * t)
            ) * np.exp(-22 * t)
            crack = rng.uniform(-1.0, 1.0, len(t)) * np.exp(-32 * t)
            signal = 0.65 * pop + 0.85 * crack

        else:  # Crash (Uzun sönen parlak bronz zil)
            duration = 0.75
            t = np.linspace(0, duration, int(self.sample_rate * duration), endpoint=False)
            noise = rng.uniform(-1.0, 1.0, len(t))
            shimmer = (
                np.sin(2 * np.pi * 3800 * t)
                + 0.7 * np.sin(2 * np.pi * 5400 * t)
                + 0.5 * np.sin(2 * np.pi * 7800 * t)
            )
            envelope = np.exp(-4.5 * t)
            signal = (noise * shimmer) * envelope

        # Tepe genliğini 0.90 seviyesine normalize et (bozulmayı / clipping'i önler)
        return signal / (np.max(np.abs(signal)) + 1e-8) * 0.90

    def _synthesize_string(
        self,
        freq: float,
        duration: float = 1.65,
        decay: float = 0.996,
        warmth_passes: int = 2,
    ) -> np.ndarray:
        """
        Karplus-Strong Fiziksel Tel Sentezi:
        Bir telin çekildiğindeki başlangıç titreşimini (kısa gürültü) her periyotta
        alçak geçiren ortalama filtreden geçirerek gerçekçi arp/gitar tınısı üretir.
        """
        rng = np.random.default_rng(int(freq * 100))
        # Yarım örnek faz gecikmesini telafi ederek tam müzik akordu elde et
        period = max(2, int(round(self.sample_rate / freq - 0.5)))
        total_samples = int(self.sample_rate * duration)

        # Başlangıç uyarımı: arp için sıcak tını elde etmek üzere hafifçe yumuşatılır
        buf = rng.uniform(-1.0, 1.0, period)
        buf -= np.mean(buf)
        for _ in range(warmth_passes):
            buf = 0.5 * buf + 0.5 * np.roll(buf, 1)

        # Her periyotta komşu örneklerin ortalamasıyla yüksek frekanslar doğal biçimde söner
        signal = np.zeros(total_samples, dtype=np.float64)
        signal[:period] = buf
        for start in range(period, total_samples, period):
            end = min(start + period, total_samples)
            buf = decay * 0.5 * (buf + np.roll(buf, -1))
            signal[start:end] = buf[: end - start]

        # 8 ms yumuşak başlangıç (tıklama önler) ve son 80 ms yumuşak bitiş zarfı
        attack = min(int(0.008 * self.sample_rate), total_samples)
        release = min(int(0.08 * self.sample_rate), total_samples)
        signal[:attack] *= np.linspace(0.0, 1.0, attack)
        signal[-release:] *= np.linspace(1.0, 0.0, release)

        return signal / (np.max(np.abs(signal)) + 1e-8) * 0.88

    def _ensure_sound_files(self):
        """assets/sounds/ altında eksik WAV dosyası varsa otomatik üretir; mevcut olanı korur."""
        for note, freq in self.PIANO_NOTES.items():
            path = os.path.join(self.assets_dir, f"piano_{note}.wav")
            if not os.path.exists(path):
                signal = self._synthesize_piano_note(freq)
                self._save_wav(path, signal)

        for drum in self.DRUM_NAMES:
            path = os.path.join(self.assets_dir, f"drum_{drum}.wav")
            if not os.path.exists(path):
                signal = self._synthesize_drum(drum)
                self._save_wav(path, signal)

        for name, freq in self.HARP_NOTES.items():
            path = os.path.join(self.assets_dir, f"string_{name}.wav")
            if not os.path.exists(path):
                signal = self._synthesize_string(freq, duration=1.75, decay=0.996, warmth_passes=3)
                self._save_wav(path, signal)

    def _load_sounds(self):
        """Tüm WAV dosyalarını açılışta bir kez RAM'e yükler (her vuruşta disk okuması olmaz)."""
        for note in self.PIANO_NOTES:
            path = os.path.join(self.assets_dir, f"piano_{note}.wav")
            self.piano_sounds[note] = pygame.mixer.Sound(path)

        for drum in self.DRUM_NAMES:
            path = os.path.join(self.assets_dir, f"drum_{drum}.wav")
            self.drum_sounds[drum] = pygame.mixer.Sound(path)

        for name in self.HARP_NOTES:
            path = os.path.join(self.assets_dir, f"string_{name}.wav")
            self.string_sounds[name] = pygame.mixer.Sound(path)

    def play_piano(self, note: str, volume: float = 0.85):
        """Belirtilen piyano notasını boş bir Pygame ses kanalında gecikmesiz çalar."""
        sound = self.piano_sounds.get(note)
        if sound is not None:
            channel = pygame.mixer.find_channel(True)  # Tüm kanallar doluysa en eskisini devral
            if channel is not None:
                channel.set_volume(float(np.clip(volume, 0.05, 1.0)))
                channel.play(sound)

    def play_drum(self, drum: str, volume: float = 1.0):
        """
        Belirtilen bateri veya darbuka sesini dinamik ses seviyesiyle (velocity) çalar.
        volume: Dikey vuruş hızından (v_y = dy / dt) ölçeklenen [0.1, 1.0] arası ses şiddeti.
        """
        sound = self.drum_sounds.get(drum)
        if sound is not None:
            channel = pygame.mixer.find_channel(True)
            if channel is not None:
                channel.set_volume(float(np.clip(volume, 0.1, 1.0)))
                channel.play(sound)

    def play_string(self, name: str, volume: float = 0.85):
        """
        Belirtilen arp veya gitar telini yatay/dikey çekiş hızından hesaplanan
        dinamik ses seviyesiyle gecikmesiz çalar.
        """
        sound = self.string_sounds.get(name)
        if sound is not None:
            channel = pygame.mixer.find_channel(True)
            if channel is not None:
                channel.set_volume(float(np.clip(volume, 0.15, 1.0)))
                channel.play(sound)


if __name__ == "__main__":
    # Bu dosya tek başına çalıştırıldığında piyano ve dinamik davul seslerini test eder
    import time

    print("Ses motoru başlatılıyor ve WAV dosyaları kontrol ediliyor...")
    engine = SoundEngine()
    print("Piyano testi (Do - Mi - Sol - İnce Do)...")
    for n in ["C4", "E4", "G4", "C5"]:
        engine.play_piano(n)
        time.sleep(0.25)

    print("Davul dinamik ses seviyesi (Velocity) testi...")
    for d, vol in [("Kick", 0.4), ("HiHat", 0.6), ("Snare", 0.85), ("Crash", 1.0)]:
        print(f" -> {d} çalınıyor (Volume: {vol})")
        engine.play_drum(d, volume=vol)
        time.sleep(0.3)

    time.sleep(0.6)
    print("Ses motoru testi başarıyla tamamlandı!")
