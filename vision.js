let mobilenetModel = null;
let detectionModel = null;
let outputPanel = null;
let sketchModelPromise = null;

async function loadSketchModel() {
    if (!sketchModelPromise) {
        sketchModelPromise = (async () => {
            if (!window.tf) {
                await new Promise((resolve, reject) => {
                    const script = document.createElement("script");

                    script.src =
                        "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";

                    script.onload = resolve;
                    script.onerror = reject;

                    document.head.appendChild(script);
                });
            }

            await window.tf.ready();

            // const base = new URL(
            //     "./sketch_model/",
            //     import.meta.url
            // );
            const base = new URL(
                "https://raw.githubusercontent.com/olimu/PyWebLib/main/runtime/sketch_model/"
            );
            

            const model = await window.tf.loadLayersModel(
                new URL("model.json", base).href
            );

            const response = await fetch(
                new URL("class.json", base).href
            );

            if (!response.ok) {
                throw new Error("Could not load sketch labels.");
            }

            const labels = await response.json();

            return { model, labels };
        })().catch(error => {
            sketchModelPromise = null;
            throw error;
        });
    }

    return sketchModelPromise;
}


export async function classifySketch(encoded, topK = 1, categoriesJSON = "null") {
    const { model, labels } = await loadSketchModel();

    const img = await decodeImage(encoded);
    const tf = window.tf;

    const canvas = document.createElement("canvas");
    canvas.width = img.width;
    canvas.height = img.height;

    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    const pixels = ctx.getImageData(
        0, 0, canvas.width, canvas.height
    ).data;

    let left = canvas.width;
    let right = -1;
    let top = canvas.height;
    let bottom = -1;

    // Find the region containing the drawing.
    for (let y = 0; y < canvas.height; y++) {
        for (let x = 0; x < canvas.width; x++) {
            const i = (y * canvas.width + x) * 4;

            const gray = (
                pixels[i] +
                pixels[i + 1] +
                pixels[i + 2]
            ) / 3;

            if (gray < 200) {
                left = Math.min(left, x);
                right = Math.max(right, x);
                top = Math.min(top, y);
                bottom = Math.max(bottom, y);
            }
        }
    }

    // Handle empty drawings.
    if (right < left || bottom < top) {
        return JSON.stringify([
            { label: "blank drawing", confidence: 0 }
        ]);
    }

    // Create the model's 28 x 28 input canvas.
    const small = document.createElement("canvas");
    small.width = 28;
    small.height = 28;

    const smallCtx = small.getContext("2d");

    smallCtx.imageSmoothingEnabled = true;
    smallCtx.imageSmoothingQuality = "high";

    const w = right - left + 1;
    const h = bottom - top + 1;

    // Test the original canvas and five centered sizes.
    const sizes = [null, 18, 20, 22, 24, 26];

    const scores = new Array(labels.length).fill(0);

    for (const size of sizes) {
        smallCtx.fillStyle = "white";
        smallCtx.fillRect(0, 0, 28, 28);

        if (size === null) {
            // Original full-canvas resizing.
            smallCtx.drawImage(canvas, 0, 0, 28, 28);
        } else {
            // Crop and center while preserving aspect ratio.
            const scale = size / Math.max(w, h);

            const newW = w * scale;
            const newH = h * scale;

            smallCtx.drawImage(
                canvas,
                left, top, w, h,
                (28 - newW) / 2,
                (28 - newH) / 2,
                newW, newH
            );
        }

        // Convert white background to 0 and black ink to 1.
        const input = tf.tidy(() => {
            return tf.browser.fromPixels(small, 1)
                .toFloat()
                .div(255)
                .neg()
                .add(1)
                .expandDims(0);
        });

        let output;

        try {
            output = model.predict(input);

            const prediction = await output.data();

            if (prediction.length !== labels.length) {
                throw new Error("Sketch model label mismatch.");
            }

            // Average the predictions across all sizes.
            for (let i = 0; i < scores.length; i++) {
                scores[i] += prediction[i] / sizes.length;
            }
        } finally {
            input.dispose();

            if (output) {
                output.dispose();
            }
        }
    }

    const categories = JSON.parse(categoriesJSON);

    let results = scores.map((score, i) => ({
        label: labels[i],
        confidence: score
    }));

    if (categories !== null) {
        results = results.filter(
            item => categories.includes(item.label)
        );
    }

    if (results.length === 0) {
        throw new Error("No matching sketch categories.");
    }

    results.sort(
        (a, b) => b.confidence - a.confidence
    );

    return JSON.stringify(
        results.slice(0, Math.max(1, topK))
    );
}


export function setOutput(element) {
    outputPanel = element;
}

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
    if (!outputPanel) {
        throw new Error("Image output is not initialized.");
    }

    const img = await decodeImage(encoded);

    img.className = "vision-output-image";
    img.alt = "Python generated image";

    outputPanel.appendChild(img);
    outputPanel.appendChild(
        document.createTextNode("\n")
    );

    outputPanel.scrollTop = outputPanel.scrollHeight;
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

        let strokes = [];
        let currentStroke = null;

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
        brush.value = "12";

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

            currentStroke = [[p.x, p.y]];
            strokes.push(currentStroke);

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

            if (currentStroke) {
                currentStroke.push([p.x, p.y]);
            }

            ctx.lineTo(p.x, p.y);
            ctx.stroke();
        
            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
        };

        // canvas.onpointerup = () => {
        //     drawing = false;
        // };

        // canvas.onpointercancel = () => {
        //     drawing = false;
        // };
        function finishStroke() {
            drawing = false;
            currentStroke = null;
        }
        
        canvas.addEventListener("pointerup", finishStroke);
        canvas.addEventListener("pointercancel", finishStroke);

        

        const reset = createButton("Clear", controls);

        reset.onclick = () => {
            clear();
            strokes = [];
            currentStroke = null;
            drawing = false;
        };
        
        const done = createButton("Done", controls);
        
        done.onclick = () => {
            try {
                const encoded = canvas
                    .toDataURL("image/png")
                    .split(",")[1];
        
                const normalized = rasterizeStrokes(strokes);

                for (const thickness of [10, 15, 20, 25, 30]) {
                    const encoded = rasterizeStrokes(strokes, thickness);
                
                    classifySketch(encoded, 5).then(result => {
                        console.log(
                            "Thickness:", thickness,
                            JSON.parse(result)
                        );
                    });
                }
        
                panel.close();
                panel.remove();
        
                resolve(JSON.stringify({
                    image: encoded,
                    normalized: normalized
                }));
            } catch (error) {
                panel.close();
                panel.remove();
                reject(error);
            }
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

function rasterizeStrokes(strokes, thickness = 10) {
    const canvas = document.createElement("canvas");

    canvas.width = 280;
    canvas.height = 280;

    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, 280, 280);

    const points = strokes.flat();

    if (points.length === 0) {
        return canvas.toDataURL("image/png").split(",")[1];
    }

    let left = Infinity;
    let right = -Infinity;
    let top = Infinity;
    let bottom = -Infinity;

    for (const [x, y] of points) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
    }

    const w = right - left;
    const h = bottom - top;

    const scale = 220 / Math.max(w, h, 1);

    const offsetX = (280 - w * scale) / 2;
    const offsetY = (280 - h * scale) / 2;

    ctx.strokeStyle = "black";
    ctx.fillStyle = "black";
    ctx.lineWidth = thickness;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const stroke of strokes) {
        if (stroke.length === 0) continue;

        ctx.beginPath();

        for (let i = 0; i < stroke.length; i++) {
            const x = (stroke[i][0] - left) * scale + offsetX;
            const y = (stroke[i][1] - top) * scale + offsetY;

            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }

        ctx.stroke();

        if (stroke.length === 1) {
            const x = (stroke[0][0] - left) * scale + offsetX;
            const y = (stroke[0][1] - top) * scale + offsetY;

            ctx.beginPath();
            ctx.arc(x, y, thickness / 2, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    return canvas.toDataURL("image/png").split(",")[1];
}
