let mobilenetModel = null;
let detectionModel = null;

const CDN = "https://cdn.jsdelivr.net/npm/";

const scripts = new Map();

function loadScript(url) {
    if (!scripts.has(url)) {
        const promise = new Promise((resolve, reject) => {
            const script = document.createElement("script");

            script.src = url;
            script.onload = resolve;

            script.onerror = () => {
                script.remove();
                reject(new Error("Could not load " + url));
            };

            document.head.appendChild(script);
        });

        scripts.set(url, promise);

        promise.catch(() => scripts.delete(url));
    }

    return scripts.get(url);
}

async function loadTensorFlow() {
    await loadScript(
        CDN + "@tensorflow/tfjs@4.22.0/dist/tf.min.js"
    );

    await window.tf.ready();
}

async function getClassifier() {
    if (!mobilenetModel) {
        mobilenetModel = (async () => {
            await loadTensorFlow();

            await loadScript(
                CDN +
                "@tensorflow-models/mobilenet@2.1.1/dist/mobilenet.min.js"
            );

            return window.mobilenet.load({
                version: 2,
                alpha: 1.0
            });
        })().catch(error => {
            mobilenetModel = null;
            throw error;
        });
    }

    return mobilenetModel;
}

async function getDetector() {
    if (!detectionModel) {
        detectionModel = (async () => {
            await loadTensorFlow();

            await loadScript(
                CDN +
                "@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js"
            );

            return window.cocoSsd.load({
                base: "lite_mobilenet_v2"
            });
        })().catch(error => {
            detectionModel = null;
            throw error;
        });
    }

    return detectionModel;
}

function decodeImage(encoded) {
    return new Promise((resolve, reject) => {
        const img = new Image();

        img.onload = () => resolve(img);
        img.onerror = () => reject(
            new Error("Invalid image.")
        );

        img.src = "data:image/png;base64," + encoded;
    });
}

function createPanel(title) {
    const panel = document.createElement("dialog");

    panel.className = "vision-panel";

    const heading = document.createElement("h3");
    heading.textContent = title;

    panel.appendChild(heading);
    document.body.appendChild(panel);

    return panel;
}

function createButton(text, parent) {
    const button = document.createElement("button");

    button.textContent = text;
    parent.appendChild(button);

    return button;
}

export async function showImage(encoded) {
    const img = await decodeImage(encoded);

    return new Promise(resolve => {
        const panel = createPanel("Image");

        panel.appendChild(img);

        const controls = document.createElement("div");
        controls.className = "vision-controls";
        panel.appendChild(controls);

        const close = createButton("Close", controls);

        close.onclick = () => panel.close();

        panel.onclose = () => {
            panel.remove();
            resolve();
        };

        panel.showModal();
    });
}

export function uploadImage() {
    return new Promise((resolve, reject) => {
        const panel = createPanel("Choose an image");

        const input = document.createElement("input");

        input.type = "file";
        input.accept = "image/*";

        panel.appendChild(input);

        const cancel = createButton("Cancel", panel);

        let completed = false;

        function finish(value, error) {
            if (completed) return;
            completed = true;

            panel.close();
            panel.remove();

            if (error) reject(error);
            else resolve(value);
        }

        cancel.onclick = () => {
            finish(null, new Error("Upload cancelled."));
        };

        panel.oncancel = event => {
            event.preventDefault();
            finish(null, new Error("Upload cancelled."));
        };

        input.onchange = async () => {
            const file = input.files[0];

            if (!file) return;

            try {
                const bitmap = await createImageBitmap(file);

                const scale = Math.min(
                    1,
                    1024 / Math.max(
                        bitmap.width,
                        bitmap.height
                    )
                );

                const canvas = document.createElement("canvas");

                canvas.width = Math.max(
                    1, Math.round(bitmap.width * scale)
                );

                canvas.height = Math.max(
                    1, Math.round(bitmap.height * scale)
                );

                const ctx = canvas.getContext("2d");

                ctx.fillStyle = "white";
                ctx.fillRect(
                    0, 0, canvas.width, canvas.height
                );

                ctx.drawImage(
                    bitmap, 0, 0,
                    canvas.width, canvas.height
                );

                bitmap.close();

                finish(
                    canvas.toDataURL("image/png").split(",")[1]
                );
            } catch (error) {
                finish(null, error);
            }
        };

        panel.showModal();
    });
}

export function drawImage(width = 400, height = 400) {
    return new Promise((resolve, reject) => {
        const panel = createPanel("Draw something!");

        const canvas = document.createElement("canvas");

        canvas.width = Math.max(
            1, Math.min(1024, Math.round(width))
        );

        canvas.height = Math.max(
            1, Math.min(1024, Math.round(height))
        );

        panel.appendChild(canvas);

        const ctx = canvas.getContext("2d");

        function clear() {
            ctx.fillStyle = "white";
            ctx.fillRect(
                0, 0, canvas.width, canvas.height
            );
        }

        clear();

        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        let drawing = false;

        const controls = document.createElement("div");
        controls.className = "vision-controls";
        panel.appendChild(controls);

        const color = document.createElement("input");

        color.type = "color";
        color.value = "#000000";

        controls.appendChild(color);

        const brush = document.createElement("input");

        brush.type = "range";
        brush.min = "1";
        brush.max = "30";
        brush.value = "6";

        controls.appendChild(brush);

        function position(event) {
            const rect = canvas.getBoundingClientRect();

            return {
                x: (event.clientX - rect.left)
                    * canvas.width / rect.width,

                y: (event.clientY - rect.top)
                    * canvas.height / rect.height
            };
        }

        canvas.onpointerdown = event => {
            drawing = true;

            canvas.setPointerCapture(event.pointerId);

            const p = position(event);

            ctx.strokeStyle = color.value;
            ctx.fillStyle = color.value;
            ctx.lineWidth = Number(brush.value);

            ctx.beginPath();
            ctx.arc(
                p.x, p.y,
                ctx.lineWidth / 2,
                0, Math.PI * 2
            );
            ctx.fill();

            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
        };

        canvas.onpointermove = event => {
            if (!drawing) return;

            const p = position(event);

            ctx.lineTo(p.x, p.y);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
        };

        canvas.onpointerup = () => {
            drawing = false;
        };

        canvas.onpointercancel = () => {
            drawing = false;
        };

        const reset = createButton("Clear", controls);
        reset.onclick = clear;

        const done = createButton("Done", controls);

        done.onclick = () => {
            const result = canvas
                .toDataURL("image/png")
                .split(",")[1];

            panel.close();
            panel.remove();

            resolve(result);
        };

        panel.oncancel = event => {
            event.preventDefault();

            panel.close();
            panel.remove();

            reject(new Error("Drawing cancelled."));
        };

        panel.showModal();
    });
}

export async function classifyImage(encoded, topK = 1) {
    const model = await getClassifier();
    const img = await decodeImage(encoded);

    const predictions = await model.classify(
        img, Math.max(1, Math.min(10, topK))
    );

    return JSON.stringify(predictions);
}

export async function detectObjects(encoded, confidence = 0.5) {
    const model = await getDetector();
    const img = await decodeImage(encoded);

    const predictions = await model.detect(
        img, 20, confidence
    );

    return JSON.stringify(predictions);
}
