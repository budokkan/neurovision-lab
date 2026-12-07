(() => {
    const lab = document.getElementById("editorial-lab");
    const find = (id) => lab.querySelector("#editorial-" + id);
    const photo = find("photo");
    const reveal = find("reveal");
    const inspect = find("inspect");
    const mode = find("mode");
    const contrast = find("contrast");
    const block = find("block");
    const split = find("split");

    async function initialize() {
        await photo.decode();
        const width = photo.naturalWidth;
        const height = photo.naturalHeight;
        const source = document.createElement("canvas");
        for (const canvas of [source, reveal, inspect]) {
            canvas.width = width;
            canvas.height = height;
        }
        const sourceContext = source.getContext("2d");
        sourceContext.drawImage(photo, 0, 0);
        const original = sourceContext.getImageData(0, 0, width, height);
        const gray = new Uint8Array(width * height);
        for (let i = 0; i < gray.length; i++) {
            const offset = 4 * i;
            gray[i] = Math.round(
                .299 * original.data[offset] + .587 * original.data[offset + 1]
                + .114 * original.data[offset + 2]
            );
        }
        const edge = new Uint8Array(gray.length);
        for (let row = 1; row < height - 1; row++) {
            for (let column = 1; column < width - 1; column++) {
                const i = row * width + column;
                const dx = gray[i + 1] - gray[i - 1];
                const dy = gray[i + width] - gray[i - width];
                edge[i] = Math.min(255, Math.hypot(dx, dy) * 2);
            }
        }
        const revealContext = reveal.getContext("2d");
        const inspectContext = inspect.getContext("2d");
        const pixels = find("pixels");
        const pixelContext = pixels.getContext("2d");
        const histogram = find("histogram");
        const histogramContext = histogram.getContext("2d");
        const processed = revealContext.createImageData(width, height);
        const sampleSize = 8;
        let x = Math.round(width * .54);
        let y = Math.round(height * .55);

        function drawSelection() {
            const left = Math.min(width - sampleSize, Math.max(0, x - sampleSize / 2));
            const top = Math.min(height - sampleSize, Math.max(0, y - sampleSize / 2));
            inspectContext.drawImage(source, 0, 0);
            const marker = 30;
            inspectContext.strokeStyle = "white";
            inspectContext.lineWidth = 2;
            inspectContext.strokeRect(x - marker / 2, y - marker / 2, marker, marker);
            pixelContext.imageSmoothingEnabled = false;
            pixelContext.drawImage(source, left, top, sampleSize, sampleSize,
                0, 0, pixels.width, pixels.height);
            const cell = pixels.width / sampleSize;
            pixelContext.strokeStyle = "#f5f0e655";
            pixelContext.beginPath();
            for (let i = 1; i < sampleSize; i++) {
                pixelContext.moveTo(i * cell, 0);
                pixelContext.lineTo(i * cell, pixels.height);
                pixelContext.moveTo(0, i * cell);
                pixelContext.lineTo(pixels.width, i * cell);
            }
            pixelContext.stroke();
            find("coordinate").textContent = `Coluna ${x} · linha ${y}`;
        }

        function adjustContrast(channel, scale) {
            return Math.max(0, Math.min(255, Math.round((channel - 128) * scale + 128)));
        }

        function updateEffect() {
            const histogramBins = new Uint32Array(64);
            const showEdges = mode.value === "edges";
            const scale = Number(contrast.value) / 100;
            const step = Number(block.value);
            for (let row = 0; row < height; row++) {
                for (let column = 0; column < width; column++) {
                    const i = row * width + column;
                    const sample = Math.floor(row / step) * step * width
                        + Math.floor(column / step) * step;
                    const input = sample * 4;
                    const offset = i * 4;
                    // Aplica uma paleta petróleo e cobre à intensidade dos contornos.
                    const strength = edge[i] / 255;
                    const red = showEdges ? Math.round(9 + strength * 246) :
                        adjustContrast(original.data[input], scale);
                    const green = showEdges ? Math.round(29 + strength * 155) :
                        adjustContrast(original.data[input + 1], scale);
                    const blue = showEdges ? Math.round(34 + strength * 68) :
                        adjustContrast(original.data[input + 2], scale);
                    processed.data[offset] = red;
                    processed.data[offset + 1] = green;
                    processed.data[offset + 2] = blue;
                    processed.data[offset + 3] = 255;
                    const luminance = Math.round(.299 * red + .587 * green + .114 * blue);
                    histogramBins[luminance >> 2]++;
                }
            }
            revealContext.putImageData(processed, 0, 0);
            find("result").textContent = showEdges ? "Contornos" : "Imagem processada";
            histogramContext.clearRect(0, 0, histogram.width, histogram.height);
            const max = Math.max(...histogramBins);
            const barWidth = histogram.width / histogramBins.length;
            histogramBins.forEach((count, index) => {
                const barHeight = count / max * histogram.height;
                const shade = Math.round(28 + index * 2.55);
                histogramContext.fillStyle = `rgb(${shade} ${shade} ${shade})`;
                histogramContext.fillRect(index * barWidth, histogram.height - barHeight,
                    barWidth, barHeight);
            });
        }

        split.addEventListener("input", () =>
            lab.style.setProperty("--reveal-split", split.value + "%"));
        mode.addEventListener("change", updateEffect);
        for (const control of [contrast, block]) {
            control.addEventListener("input", () => {
                mode.value = "tone";
                updateEffect();
            });
        }
        inspect.addEventListener("click", (event) => {
            const rect = inspect.getBoundingClientRect();
            x = Math.max(0, Math.min(width - 1, Math.floor((event.clientX - rect.left) * width / rect.width)));
            y = Math.max(0, Math.min(height - 1, Math.floor((event.clientY - rect.top) * height / rect.height)));
            drawSelection();
        });
        inspect.addEventListener("keydown", (event) => {
            const moves = { ArrowUp: [0, -1], ArrowDown: [0, 1],
                ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
            const move = moves[event.key];
            if (!move) return;
            event.preventDefault();
            x = Math.max(0, Math.min(width - 1, x + move[0]));
            y = Math.max(0, Math.min(height - 1, y + move[1]));
            drawSelection();
        });
        updateEffect();
        drawSelection();
    }
    initialize().catch(() => {
        find("result").textContent = "Comparação indisponível";
        split.disabled = true;
    });
})();
