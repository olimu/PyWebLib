let mobilenetModel = null;
let detectionModel = null;
let outputPanel = null;
let sketchModelPromise = null;

async function loadSketchModel() {
    if (!sketchModelPromise) {
        sketchModelPromise = (async () => {
            await loadTensorFlow();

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

let sketchResizerPromise = null;

function getSketchResizer() {
    if (!sketchResizerPromise) {
        sketchResizerPromise = import(
            "https://cdn.jsdelivr.net/npm/pica@9.0.1/+esm"
        ).then(module => module.default()).catch(error => {
            sketchResizerPromise = null;
            throw error;
        });
    }

    return sketchResizerPromise;
}

export async function classifySketch(
    encoded, topK = 1, categoriesJSON = "null"
) {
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

    const small = document.createElement("canvas");
    small.width = 28;
    small.height = 28;

    // High-quality resizing using Pica.
    const resizer = await getSketchResizer();

    await resizer.resize(canvas, small);

    // Black background, white strokes, values in [0, 1].
    const input = tf.tidy(() =>
        tf.browser.fromPixels(small, 1)
            .toFloat()
            .div(255)
            .neg()
            .add(1)
            .expandDims(0)
    );

    let output;

    try {
        output = model.predict(input);

        const scores = Array.from(await output.data());

        if (scores.length !== labels.length) {
            throw new Error("Sketch model label mismatch.");
        }

        const categories = JSON.parse(categoriesJSON);

        let results = labels.map((label, i) => ({
            label: label,
            confidence: scores[i]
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
    } finally {
        input.dispose();

        if (output) {
            output.dispose();
        }
    }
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
    if (!window.tf) {
        await loadScript(
            CDN + "@tensorflow/tfjs@4.22.0/dist/tf.min.js"
        );
    }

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

let cancelDrawing = null;
export function drawImage(width = 400, height = 400, prompt = "Draw something!", host = null) {
    return new Promise((resolve, reject) => {
        const panel = host ? document.createElement("section") : createPanel(String(prompt));
        if (host) {
            panel.className = "pwl-game-sketchpad";
            panel.style.cssText = "box-sizing:border-box;flex:0 0 auto;min-width:0;padding:12px;background:#203c32;color:white;text-align:center;border-radius:10px;";
            const heading = document.createElement("h3");
            heading.textContent = String(prompt);
            heading.style.margin = "0 0 6px";
            panel.appendChild(heading);
            host.appendChild(panel);
        }
        let completed = false;
        function finish(value, error) {
            if (completed) return;
            completed = true;
            cancelDrawing = null;
            if (!host) panel.close();
            panel.remove();
            if (error) reject(error); else resolve(value);
        }
        cancelDrawing = () => finish(null, new Error("Drawing cancelled."));

        const canvas = document.createElement("canvas");

        canvas.width = Math.max(
            1, Math.min(1024, Math.round(width))
        );

        canvas.height = Math.max(
            1, Math.min(1024, Math.round(height))
        );

        canvas.style.cssText = "display:block;max-width:100%;height:auto;margin:8px auto;touch-action:none;background:white;";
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
        if (host) controls.style.cssText = "display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:6px;margin-top:6px;";
        panel.appendChild(controls);

        const color = document.createElement("input");

        color.type = "color";
        color.value = "#000000";

        controls.appendChild(color);

        const brush = document.createElement("input");

        brush.type = "range";
        brush.min = "1";
        brush.max = "30";
        brush.value = "15";
        if (host) brush.style.width = "min(100px, 100%)";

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

                finish(JSON.stringify({
                    image: encoded,
                    normalized: normalized
                }));
            } catch (error) {
                finish(null, error);
            }
        };

        panel.oncancel = event => {
            event.preventDefault();

            finish(null, new Error("Drawing cancelled."));
        };

        if (!host) panel.showModal();
        else if (!document.body.classList.contains("pwl-game-fs")) panel.scrollIntoView({block: "nearest"});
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

export function cancelActiveDrawing() { if (cancelDrawing) cancelDrawing(); }

// Small RGB CNN for classroom experiments.
const customModels = new Map();
let customSerial = 0;
let currentTraining = null;
export function cancelCustomTraining() {
    if (currentTraining) { currentTraining.cancelled = true; currentTraining.model.stopTraining = true; }
}
export function disposeCustom(id) {
    const entry = customModels.get(id);
    if (entry) { entry.model.dispose(); entry.model.optimizer.dispose(); customModels.delete(id); }
}
function customEntry(id) {
    const entry = customModels.get(id);
    if (!entry) throw new Error('This model is no longer available. Train it again.');
    return entry;
}
async function customPixels(encoded) {
    const img = await decodeImage(encoded);
    const c = document.createElement('canvas'); c.width = c.height = 32;
    const ctx = c.getContext('2d'); ctx.fillStyle = 'white'; ctx.fillRect(0,0,32,32);
    ctx.drawImage(img,0,0,32,32);
    return window.tf.tidy(() => window.tf.browser.fromPixels(c).toFloat().div(255));
}
function customPanel(title) {
    if (!outputPanel) throw new Error('Output is not initialized.');
    const panel = document.createElement('div');
    const heading = document.createElement('strong'); heading.textContent = title;
    panel.appendChild(heading); outputPanel.appendChild(panel); return panel;
}
function customCanvas(parent,w,h) {
    const c = document.createElement('canvas'); c.width=w; c.height=h;
    c.style.maxWidth='100%'; c.style.display='block'; parent.appendChild(c); return c;
}
export async function trainCustom(encoded, epochs=20) {
    await loadTensorFlow();
    const tf=window.tf, data=JSON.parse(encoded);
    const labels=[...new Set(data.map(x=>x[1]))].sort();
    if (labels.length<2 || !data.length) throw new Error('Training needs at least two labels.');
    if (currentTraining) throw new Error('Training is already running.');
    const model=tf.sequential();
    model.add(tf.layers.conv2d({inputShape:[32,32,3],filters:8,kernelSize:3,activation:'relu'}));
    model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
    model.add(tf.layers.conv2d({filters:16,kernelSize:3,activation:'relu'}));
    model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({units:16,activation:'relu'}));
    model.add(tf.layers.dense({units:labels.length,activation:'softmax'}));
    model.compile({optimizer:tf.train.adam(.001),loss:'categoricalCrossentropy',metrics:['accuracy']});
    const job={model,cancelled:false}; currentTraining=job;
    const images=[]; let xs,ys,success=false;
    try {
        const panel=customPanel('Training classifier');
        const status=document.createElement('div'); panel.appendChild(status);
        const graph=customCanvas(panel,420,200), ctx=graph.getContext('2d');
        const history=[];
        for (let i=0;i<data.length;i++) {
            if(job.cancelled) throw new Error('Training stopped.');
            images.push(await customPixels(data[i][0]));
            if(i%32===0) {status.textContent=`Preparing images: ${i+1}/${data.length}`; await tf.nextFrame();}
        }
        xs=tf.stack(images); images.splice(0).forEach(t=>t.dispose());
        ys=tf.tidy(()=>tf.oneHot(tf.tensor1d(data.map(x=>labels.indexOf(x[1])),'int32'),labels.length));
        await model.fit(xs,ys,{epochs,batchSize:32,shuffle:true,callbacks:{
            onBatchEnd:async()=>{if(job.cancelled) model.stopTraining=true;},
            onEpochEnd:async(epoch,logs)=>{
                const acc=logs.acc ?? logs.accuracy;
                history.push(logs.loss);
                status.textContent=`Epoch ${epoch+1}/${epochs} | Loss: ${logs.loss.toFixed(3)} | Accuracy: ${(100*acc).toFixed(1)}%`;
                ctx.fillStyle='white';ctx.fillRect(0,0,420,200);ctx.fillStyle='#222';ctx.font='13px sans-serif';ctx.fillText('Training loss',12,16);ctx.fillText('Epoch',195,194);
                ctx.strokeStyle='#777';ctx.beginPath();ctx.moveTo(45,24);ctx.lineTo(45,170);ctx.lineTo(405,170);ctx.stroke();
                const max=Math.max(.01,...history);ctx.fillText(max.toFixed(2),4,30);ctx.fillText('0',25,170);ctx.fillText('1',42,184);ctx.fillText(String(epochs),390,184);
                ctx.strokeStyle='#2563eb';ctx.lineWidth=2;ctx.beginPath();history.forEach((v,i)=>{const x=45+360*i/Math.max(1,epochs-1),y=170-140*v/max;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();
                await tf.nextFrame();
            }}});
        if(job.cancelled) throw new Error('Training stopped.');
        const id=String(++customSerial);customModels.set(id,{model,labels});success=true;return id;
    } finally {
        images.forEach(t=>t.dispose());xs?.dispose();ys?.dispose();currentTraining=null;
        if(!success){model.dispose();model.optimizer.dispose();}
    }
}
export async function predictCustom(id,encoded) {
    const {model,labels}=customEntry(id),tf=window.tf,x=await customPixels(encoded);
    try {return tf.tidy(()=>{const p=model.predict(x.expandDims(0)).dataSync();const i=p.indexOf(Math.max(...p));return JSON.stringify({label:labels[i],confidence:p[i]});});} finally{x.dispose();}
}
export async function customFeatures(id,encoded) {
    const {model}=customEntry(id),tf=window.tf,x=await customPixels(encoded);
    try {
        const maps=tf.tidy(()=>{const a=model.layers[0].apply(x.expandDims(0));const b=model.layers[2].apply(model.layers[1].apply(a));return [a,b].map(t=>({shape:t.shape.slice(1),values:Array.from(t.dataSync())}));});
        const panel=customPanel('Learned feature maps');
        for(let layer=0;layer<maps.length;layer++){
            const {shape:[h,w,n],values}=maps[layer];const c=customCanvas(panel,400,24+Math.ceil(n/4)*100),ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height);ctx.fillStyle='#222';ctx.font='12px sans-serif';ctx.fillText(`Convolutional layer ${layer+1}`,5,15);
            for(let k=0;k<n;k++){
                const tile=document.createElement('canvas');tile.width=w;tile.height=h;const tc=tile.getContext('2d'),im=tc.createImageData(w,h);let max=0;for(let p=0;p<w*h;p++)max=Math.max(max,values[p*n+k]);
                for(let p=0;p<w*h;p++){const v=max?255*values[p*n+k]/max:0;im.data.set([v,v,v,255],p*4);}tc.putImageData(im,0,0);const left=(k%4)*100,top=24+Math.floor(k/4)*100;ctx.fillText(`Feature ${k+1}`,left+5,top+12);ctx.imageSmoothingEnabled=false;ctx.drawImage(tile,left+5,top+16,80,80);
            }
        }
    }finally{x.dispose();}
}
export async function customExplain(id,encoded) {
    const {model,labels}=customEntry(id),tf=window.tf,x=await customPixels(encoded);
    try {
        const pixels=Array.from(x.dataSync()),base=tf.tidy(()=>Array.from(model.predict(x.expandDims(0)).dataSync())),k=base.indexOf(Math.max(...base));
        const heat=new Float32Array(1024),counts=new Float32Array(1024);
        for(let y=0;y<=26;y+=2){
            for(let col=0;col<=26;col+=2){
                const masked=pixels.slice();for(let j=y;j<y+6;j++)for(let i=col;i<col+6;i++)for(let ch=0;ch<3;ch++)masked[(j*32+i)*3+ch]=.5;
                const p=tf.tidy(()=>model.predict(tf.tensor4d(masked,[1,32,32,3])).dataSync()[k]);
                for(let j=y;j<y+6;j++)for(let i=col;i<col+6;i++){heat[j*32+i]+=base[k]-p;counts[j*32+i]++;}
            }await tf.nextFrame();
        }
        for(let i=0;i<1024;i++)heat[i]=Math.max(0,heat[i]/Math.max(1,counts[i]));
        const max=Math.max(...heat),panel=customPanel(`Prediction: ${labels[k]} (${(base[k]*100).toFixed(1)}%)`),c=customCanvas(panel,420,158),ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,420,158);ctx.fillStyle='#222';ctx.font='12px sans-serif';
        for(let mode=0;mode<3;mode++){
            ctx.fillText(['Original','Importance','Overlay'][mode],mode*140+5,15);const tile=document.createElement('canvas');tile.width=tile.height=32;const tc=tile.getContext('2d'),im=tc.createImageData(32,32);
            for(let i=0;i<1024;i++){const v=max?heat[i]/max:0,hot=[Math.min(255,v*765),Math.max(0,Math.min(255,(v-.33)*765)),Math.max(0,Math.min(255,(v-.66)*765))];const a=mode===2?v*.75:mode===1?1:0;im.data.set([...hot.map((h,j)=>h*a+pixels[i*3+j]*255*(1-a)),255],i*4);}tc.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(tile,mode*140+5,20,128,128);
        }
        const note=document.createElement('div');note.textContent=`Brightest region: ${(max*100).toFixed(2)} percentage-point confidence decrease. Colors scaled per image.`;panel.appendChild(note);
    }finally{x.dispose();}
}
