/**
 * ステム単位の立体音響プレイヤー。
 *
 * 各ステムの左右チャンネルをHRTFパンナーで聴取者の周囲に配置し、部屋の残響を加える。
 * 再生とWAV書き出しは同じ StemGraph を使うため、聴こえた通りの音が書き出される。
 *
 * 角度: 0°=正面, +90°=右, ±180°=背後 / 距離: メートル相当
 */
(function () {
    'use strict';

    const ROOMS = {
        dry: { label: 'なし', seconds: 0, wet: 0 },
        room: { label: '部屋', seconds: 0.5, wet: 0.22, tone: 7000 },
        club: { label: 'クラブ', seconds: 1.1, wet: 0.3, tone: 5000 },
        hall: { label: 'ホール', seconds: 2.4, wet: 0.42, tone: 6000 },
        dome: { label: 'ドーム', seconds: 4.5, wet: 0.5, tone: 3800 },
    };

    // width: ステムの左右の開き(度) / orbits: 回転の対象か
    const place = (angle, height, distance, width, orbits = false) =>
        ({ angle, height, distance, width, orbits });

    const SCENES = {
        stage: {
            label: 'ライブステージ', room: 'hall', orbit: 0,
            stems: {
                vocals: place(0, 5, 1.2, 10),
                drums: place(0, 0, 2.4, 50),
                bass: place(-25, 0, 1.8, 10),
                other: place(38, 0, 1.8, 60),
                guitar: place(80, 0, 1.9, 30),
                piano: place(-85, 0, 1.9, 40),
                synth: place(-50, 10, 2.0, 50),
            },
        },
        surround: {
            label: '360° サラウンド', room: 'room', orbit: 0,
            stems: {
                vocals: place(0, 0, 1.0, 20),
                drums: place(180, 0, 1.5, 120),
                bass: place(0, -20, 1.2, 10),
                other: place(90, 10, 1.4, 60),
                guitar: place(50, 5, 1.4, 40),
                piano: place(-50, 5, 1.4, 40),
                synth: place(-90, 25, 1.4, 60),
            },
        },
        orbit: {
            label: '8D 回転', room: 'club', orbit: 36,
            stems: {
                vocals: place(0, 0, 1.1, 15, true),
                drums: place(0, 0, 1.6, 60),
                bass: place(0, 0, 1.2, 10),
                other: place(120, 10, 1.3, 40, true),
                guitar: place(60, 0, 1.3, 30, true),
                piano: place(-60, 0, 1.3, 30, true),
                synth: place(-120, 10, 1.3, 40, true),
            },
        },
        intimate: {
            label: '耳元', room: 'dry', orbit: 0,
            stems: {
                vocals: place(35, 0, 0.7, 10),
                drums: place(0, 0, 2.2, 70),
                bass: place(0, 0, 1.4, 10),
                other: place(-75, 0, 1.1, 30),
                guitar: place(-40, 0, 1.1, 20),
                piano: place(75, 0, 1.2, 30),
                synth: place(110, 0, 1.4, 40),
            },
        },
        cathedral: {
            label: '大聖堂', room: 'dome', orbit: 0,
            stems: {
                vocals: place(0, 35, 2.0, 40),
                drums: place(0, 0, 3.2, 60),
                bass: place(0, -10, 1.8, 20),
                other: place(60, 30, 2.2, 70),
                guitar: place(30, 15, 2.2, 50),
                piano: place(-30, 15, 2.2, 50),
                synth: place(-60, 50, 2.4, 90),
            },
        },
    };

    function createSettings(sceneId) {
        const scene = SCENES[sceneId];
        const stems = {};
        for (const [name, position] of Object.entries(scene.stems)) {
            stems[name] = { volume: 1, muted: false, solo: false, ...position };
        }
        return { enabled: true, room: scene.room, orbit: scene.orbit, stems };
    }

    /** 指数減衰ノイズによる部屋の残響。毎回同じ響きになるよう固定シードの乱数を使う */
    function createImpulse(ctx, room) {
        const rate = ctx.sampleRate;
        const length = Math.ceil(room.seconds * rate);
        const predelay = Math.floor(0.012 * rate);
        const buffer = ctx.createBuffer(2, length, rate);
        const smooth = Math.exp(-2 * Math.PI * room.tone / rate);
        for (let ch = 0; ch < 2; ch++) {
            const data = buffer.getChannelData(ch);
            let seed = 12345 + ch * 777;
            let low = 0;
            let energy = 0;
            for (let i = predelay; i < length; i++) {
                seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
                const noise = seed / 2147483648 - 1;
                low = noise * (1 - smooth) + low * smooth;
                data[i] = low * Math.exp(-6.9 * i / length);
                energy += data[i] * data[i];
            }
            const scale = 1 / Math.sqrt(energy || 1);
            for (let i = 0; i < length; i++) data[i] *= scale;
        }
        return buffer;
    }

    /** ステム -> (直結 / HRTF+残響) -> リミッター の音声グラフ */
    class StemGraph {
        constructor(ctx, output, names) {
            this.ctx = ctx;
            this.limiter = new DynamicsCompressorNode(ctx, {
                threshold: -3, knee: 0, ratio: 20, attack: 0.002, release: 0.12,
            });
            this.directBus = ctx.createGain();
            this.spatialBus = ctx.createGain();
            this.reverbSend = ctx.createGain();
            this.reverbReturn = ctx.createGain();
            this.convolver = new ConvolverNode(ctx, { disableNormalization: true });

            this.directBus.connect(this.limiter);
            this.spatialBus.connect(this.limiter);
            this.reverbSend.connect(this.convolver)
                .connect(this.reverbReturn)
                .connect(this.spatialBus);
            this.limiter.connect(output);

            this.channels = {};
            for (const name of names) this.channels[name] = this._createChannel();
        }

        _createChannel() {
            const input = this.ctx.createGain();
            const splitter = this.ctx.createChannelSplitter(2);
            input.connect(this.directBus);
            input.connect(this.reverbSend);
            input.connect(splitter);
            const panners = [0, 1].map((ch) => {
                const panner = new PannerNode(this.ctx, {
                    panningModel: 'HRTF',
                    distanceModel: 'inverse',
                    refDistance: 1,
                    rolloffFactor: 0.7,
                });
                splitter.connect(panner, ch);
                panner.connect(this.spatialBus);
                return panner;
            });
            return { input, panners };
        }

        _set(param, value, immediate) {
            if (immediate) param.value = value;
            else param.setTargetAtTime(value, this.ctx.currentTime, 0.03);
        }

        apply(settings, songTime, immediate = false) {
            const names = Object.keys(this.channels);
            const anySolo = names.some((n) => settings.stems[n].solo);
            for (const name of names) {
                const stem = settings.stems[name];
                const audible = !stem.muted && (!anySolo || stem.solo);
                this._set(this.channels[name].input.gain, audible ? stem.volume : 0, immediate);
            }
            const room = ROOMS[settings.room];
            if (this.roomId !== settings.room) {
                this.roomId = settings.room;
                this.convolver.buffer = room.seconds ? createImpulse(this.ctx, room) : null;
            }
            this._set(this.reverbReturn.gain, room.wet, immediate);
            this._set(this.directBus.gain, settings.enabled ? 0 : 1, immediate);
            this._set(this.spatialBus.gain, settings.enabled ? 1 : 0, immediate);
            this.updatePositions(settings, songTime, immediate);
        }

        updatePositions(settings, songTime, immediate = false) {
            for (const [name, { panners }] of Object.entries(this.channels)) {
                panners.forEach((panner, ch) => {
                    const [x, y, z] = StemGraph.position(settings, name, ch, songTime);
                    this._set(panner.positionX, x, immediate);
                    this._set(panner.positionY, y, immediate);
                    this._set(panner.positionZ, z, immediate);
                });
            }
        }

        /** 書き出し用に、回転の動きをあらかじめ予約する */
        scheduleOrbit(settings, duration) {
            if (!settings.enabled || !settings.orbit) return;
            for (const [name, { panners }] of Object.entries(this.channels)) {
                if (!settings.stems[name].orbits) continue;
                panners.forEach((panner, ch) => {
                    const params = [panner.positionX, panner.positionY, panner.positionZ];
                    for (let i = 0; i * 0.1 <= duration; i++) {
                        const target = StemGraph.position(settings, name, ch, i * 0.1);
                        params.forEach((param, axis) => {
                            if (i === 0) param.setValueAtTime(target[axis], 0);
                            else param.linearRampToValueAtTime(target[axis], i * 0.1);
                        });
                    }
                });
            }
        }

        static currentAngle(settings, name, songTime) {
            const stem = settings.stems[name];
            return stem.angle + (stem.orbits ? settings.orbit * songTime : 0);
        }

        /** Web Audio の座標系 (x=右, y=上, -z=正面) での位置 */
        static position(settings, name, ch, songTime) {
            const { width, height, distance } = settings.stems[name];
            const spread = (ch ? 1 : -1) * width / 2;
            const azimuth = (StemGraph.currentAngle(settings, name, songTime) + spread) * Math.PI / 180;
            const elevation = height * Math.PI / 180;
            return [
                distance * Math.sin(azimuth) * Math.cos(elevation),
                distance * Math.sin(elevation),
                -distance * Math.cos(azimuth) * Math.cos(elevation),
            ];
        }

        disconnect() {
            this.limiter.disconnect();
        }
    }

    function encodeWav(buffer) {
        const left = buffer.getChannelData(0);
        const right = buffer.getChannelData(1);
        let peak = 0;
        for (let i = 0; i < left.length; i++) {
            peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]));
        }
        const scale = (peak > 0.99 ? 0.99 / peak : 1) * 32767;
        const bytes = left.length * 4;
        const view = new DataView(new ArrayBuffer(44 + bytes));
        const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
        text(0, 'RIFF');
        view.setUint32(4, 36 + bytes, true);
        text(8, 'WAVEfmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true); // PCM
        view.setUint16(22, 2, true); // ステレオ
        view.setUint32(24, buffer.sampleRate, true);
        view.setUint32(28, buffer.sampleRate * 4, true);
        view.setUint16(32, 4, true);
        view.setUint16(34, 16, true);
        text(36, 'data');
        view.setUint32(40, bytes, true);
        for (let i = 0; i < left.length; i++) {
            view.setInt16(44 + i * 4, left[i] * scale, true);
            view.setInt16(46 + i * 4, right[i] * scale, true);
        }
        return new Blob([view], { type: 'audio/wav' });
    }

    /**
     * 複数ステムをサンプル単位で同期再生するプレイヤー。
     * currentTime / duration は常に「原曲の時間」で表し、テンポの変わったリミックスでも
     * コードやサビの解析結果とそのまま照合できる。実際の再生時間は renderTime / renderDuration。
     */
    class SpatialPlayer extends EventTarget {
        constructor() {
            super();
            this.ctx = new (window.AudioContext || window.webkitAudioContext)();
            this.analyser = this.ctx.createAnalyser();
            this.analyser.fftSize = 256;
            this.analyser.connect(this.ctx.destination);
            this.settings = createSettings('stage');
            this.track = null;
            this.graph = null;
            this.paused = true;
            this._offset = 0;
            this._startedAt = 0;
            this._sources = [];
            this._cache = new Map();
            this._loadId = 0;
            // 画面非表示でも回転と終了判定が続くよう requestAnimationFrame は使わない
            setInterval(() => this._tick(), 50);
        }

        /** variant: { key, stems: {name: url}, timeRatio } */
        async load(variant) {
            const loadId = ++this._loadId;
            const track = this._cache.get(variant.key) || await this._fetchTrack(variant);
            if (loadId !== this._loadId) return;

            // デコード済み音源は大きいため、原曲と直近のリミックスだけ保持する
            const original = this._cache.get('original');
            this._cache = new Map([[track.key, track]]);
            if (original) this._cache.set('original', original);

            const position = this.currentTime;
            this._stopSources();
            if (this.graph) this.graph.disconnect();
            this.track = track;
            this._offset = Math.min(position * track.ratio, this.renderDuration);
            this.graph = new StemGraph(this.ctx, this.analyser, this.stemNames);
            this.graph.apply(this.settings, this._offset, true);
            if (!this.paused) this._startSources();
            this.dispatchEvent(new Event('trackchange'));
        }

        async _fetchTrack(variant) {
            const entries = await Promise.all(
                Object.entries(variant.stems).map(async ([name, url]) => {
                    const response = await fetch(url);
                    if (!response.ok) throw new Error(`音源を取得できませんでした (${name})`);
                    return [name, await this.ctx.decodeAudioData(await response.arrayBuffer())];
                }),
            );
            return { key: variant.key, ratio: variant.timeRatio, buffers: Object.fromEntries(entries) };
        }

        reset() {
            this._loadId++;
            this.pause();
            this._offset = 0;
            this.track = null;
            this._cache.clear();
        }

        get stemNames() { return this.track ? Object.keys(this.track.buffers) : []; }
        get ratio() { return this.track ? this.track.ratio : 1; }
        get renderDuration() {
            if (!this.track) return 0;
            return Math.max(...Object.values(this.track.buffers).map((b) => b.duration));
        }
        get renderTime() {
            if (this.paused) return this._offset;
            const elapsed = this.ctx.currentTime - this._startedAt;
            return Math.min(Math.max(elapsed, 0), this.renderDuration);
        }
        get duration() { return this.renderDuration / this.ratio; }
        get currentTime() { return this.renderTime / this.ratio; }
        set currentTime(seconds) {
            this._stopSources();
            this._offset = Math.min(Math.max(seconds * this.ratio, 0), this.renderDuration);
            if (!this.paused) this._startSources();
            this.dispatchEvent(new Event('timeupdate'));
        }

        async play() {
            await this.ctx.resume();
            if (!this.track || !this.paused) return;
            if (this._offset >= this.renderDuration - 0.05) this._offset = 0;
            this.paused = false;
            this._startSources();
            this.dispatchEvent(new Event('play'));
        }

        pause() {
            if (this.paused) return;
            this._offset = this.renderTime;
            this._stopSources();
            this.paused = true;
            this.dispatchEvent(new Event('pause'));
        }

        _startSources() {
            const when = this.ctx.currentTime + 0.03;
            this._startedAt = when - this._offset;
            this._sources = this._connectSources(this.ctx, this.graph, this.track, when, this._offset);
        }

        _connectSources(ctx, graph, track, when, offset) {
            return Object.entries(track.buffers).map(([name, buffer]) => {
                const source = ctx.createBufferSource();
                source.buffer = buffer;
                source.connect(graph.channels[name].input);
                source.start(when, offset);
                return source;
            });
        }

        _stopSources() {
            for (const source of this._sources) {
                source.stop();
                source.disconnect();
            }
            this._sources = [];
        }

        _tick() {
            if (this.paused || !this.track) return;
            if (this.settings.enabled && this.settings.orbit) {
                this.graph.updatePositions(this.settings, this.renderTime);
            }
            this.dispatchEvent(new Event('timeupdate'));
            if (this.renderTime >= this.renderDuration) this.pause();
        }

        updateSettings(change) {
            Object.assign(this.settings, change);
            if (this.graph) this.graph.apply(this.settings, this.renderTime);
        }

        updateStem(name, change) {
            Object.assign(this.settings.stems[name], change);
            this.updateSettings({});
        }

        /** 音量・ミュート・ソロを保ったまま配置だけ切り替える */
        applyScene(sceneId) {
            const next = createSettings(sceneId);
            for (const [name, stem] of Object.entries(next.stems)) {
                const { volume, muted, solo } = this.settings.stems[name];
                Object.assign(stem, { volume, muted, solo });
            }
            this.updateSettings(next);
        }

        /** 現在の設定をそのままステレオ (バイノーラル) のAudioBufferに描画する */
        async renderOffline() {
            const track = this.track;
            const settings = structuredClone(this.settings);
            const tail = settings.enabled ? ROOMS[settings.room].seconds : 0;
            const duration = this.renderDuration + tail;
            const rate = this.ctx.sampleRate;
            const offline = new OfflineAudioContext(2, Math.ceil(duration * rate), rate);
            const graph = new StemGraph(offline, offline.destination, Object.keys(track.buffers));
            graph.apply(settings, 0, true);
            graph.scheduleOrbit(settings, duration);
            this._connectSources(offline, graph, track, 0, 0);
            return offline.startRendering();
        }

        async exportWav() {
            return encodeWav(await this.renderOffline());
        }
    }

    window.SpatialAudio = { SpatialPlayer, StemGraph, SCENES, ROOMS };
})();
