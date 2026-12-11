from PIL import Image as PILImage
from PIL import ImageDraw, ImageFilter, ImageOps
from io import BytesIO
from pyodide.http import pyfetch
import base64


class Image:

    def __init__(self, data):
        self.data = data.convert("RGB")

    @property
    def width(self):
        return self.data.width

    @property
    def height(self):
        return self.data.height

    def get_pixel(self, x, y):
        return self.data.getpixel((int(x), int(y)))

    def set_pixel(self, x, y, r, g, b):
        color = tuple(
            max(0, min(255, int(v)))
            for v in (r, g, b)
        )

        self.data.putpixel((int(x), int(y)), color)

    def copy(self):
        return Image(self.data.copy())

    def grayscale(self):
        self.data = ImageOps.grayscale(
            self.data
        ).convert("RGB")
        return self

    def invert(self):
        self.data = ImageOps.invert(self.data)
        return self

    def blur(self, radius=2):
        self.data = self.data.filter(
            ImageFilter.GaussianBlur(radius)
        )
        return self

    def edges(self):
        self.data = self.data.filter(
            ImageFilter.FIND_EDGES
        )
        return self

    def resize(self, width, height):
        self.data = self.data.resize(
            (int(width), int(height))
        )
        return self

    def rotate(self, degrees):
        self.data = self.data.rotate(
            degrees, expand=True
        )
        return self

    def flip(self):
        self.data = ImageOps.mirror(self.data)
        return self

    def crop(self, x, y, width, height):
        self.data = self.data.crop(
            (x, y, x + width, y + height)
        )
        return self

    def rectangle(self, x, y, width, height, color):
        draw = ImageDraw.Draw(self.data)

        draw.rectangle(
            (x, y, x + width, y + height),
            fill=color
        )

    def circle(self, x, y, radius, color):
        draw = ImageDraw.Draw(self.data)

        draw.ellipse(
            (x - radius, y - radius,
             x + radius, y + radius),
            fill=color
        )

    def line(self, x1, y1, x2, y2,
             color="black", width=1):

        draw = ImageDraw.Draw(self.data)

        draw.line(
            (x1, y1, x2, y2),
            fill=color,
            width=width
        )

    def to_base64(self):
        buffer = BytesIO()
        self.data.save(buffer, format="PNG")

        return base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

    def save(self, filename):
        self.data.save(filename)

    async def show(self):
        from pyweblib_vision import showImage

        await showImage(self.to_base64())


def new(width=400, height=400, color="white"):
    return Image(
        PILImage.new("RGB", (width, height), color)
    )


def load(filename):
    return Image(PILImage.open(filename))


async def load_url(url):
    response = await pyfetch(url)

    if not response.ok:
        raise RuntimeError("Could not load image.")

    data = await response.bytes()

    return Image(PILImage.open(BytesIO(data)))


async def upload():
    from pyweblib_vision import uploadImage

    encoded = await uploadImage()

    data = base64.b64decode(str(encoded))

    return Image(PILImage.open(BytesIO(data)))


async def canvas(width=400, height=400):
    from pyweblib_vision import drawImage

    encoded = await drawImage(width, height)

    data = base64.b64decode(str(encoded))

    return Image(PILImage.open(BytesIO(data)))
