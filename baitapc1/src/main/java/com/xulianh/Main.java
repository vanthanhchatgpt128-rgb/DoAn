package com.xulianh;

import nu.pattern.OpenCV;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.highgui.HighGui;
import org.opencv.imgcodecs.Imgcodecs;

public class Main {

    // Đường dẫn hai ảnh đầu vào
    private static final String IMAGE_256 =
            "src/main/resources/images/anh256.jpg";

    private static final String IMAGE_512 =
            "src/main/resources/images/anh512.jpg";

    private static final int HIST_WIDTH = 768;
    private static final int HIST_HEIGHT = 512;
    private static final int HIST_TOP = 20;
    private static final int HIST_BOTTOM = 475;

    public static void main(String[] args) {

        OpenCV.loadLocally();

        processImage(IMAGE_256, "Anh 256x256");
        processImage(IMAGE_512, "Anh 512x512");

        System.out.println("Da xu ly xong!");
        System.out.println("Nhan phim bat ky de ket thuc.");

        HighGui.waitKey(0);
        HighGui.destroyAllWindows();
    }

    // =====================================================
    // XU LY MOT ANH
    // =====================================================

    private static void processImage(String path, String title) {

        Mat original = Imgcodecs.imread(path);

        if (original.empty()) {
            System.out.println("Khong doc duoc anh: " + path);
            return;
        }

        System.out.println("\nDang xu ly: " + path);
        System.out.println("Kich thuoc: "
                + original.cols() + " x " + original.rows());

        // 1. Tinh histogram anh mau
        int[][] colorHist = calculateColorHistogram(original);

        Mat colorHistogramImage =
                drawColorHistogram(colorHist);

        // 2, 3. Chuyen anh mau sang anh xam
        Mat gray = convertToGrayByAverage(original);

        // 4. Tinh histogram anh xam
        int[] grayHist = calculateGrayHistogram(gray);

        Mat grayHistogramImage =
                drawGrayHistogram(grayHist);

        // 5. Can bang histogram anh xam
        Mat equalizedGray = equalizeGray(gray);

        int[] equalizedGrayHist =
                calculateGrayHistogram(equalizedGray);

        Mat equalizedGrayHistogramImage =
                drawGrayHistogram(equalizedGrayHist);

        // 6a. Can bang histogram trong khong gian RGB
        Mat equalizedRGB = equalizeRGB(original);

        // 6b. Can bang histogram trong khong gian YCrCb
        Mat equalizedYCrCb = equalizeYCrCb(original);

        // Hien thi ket qua
        HighGui.imshow(title + " - Anh goc", original);

        HighGui.imshow(title + " - Histogram RGB",
                colorHistogramImage);

        HighGui.imshow(title + " - Anh xam", gray);

        HighGui.imshow(title + " - Histogram anh xam",
                grayHistogramImage);

        HighGui.imshow(title + " - Anh xam can bang",
                equalizedGray);

        HighGui.imshow(title + " - Histogram anh xam can bang",
                equalizedGrayHistogramImage);

        HighGui.imshow(title + " - Can bang RGB",
                equalizedRGB);

        HighGui.imshow(title + " - Can bang YCrCb",
                equalizedYCrCb);
    }

    // =====================================================
    // CAU 1: TINH HISTOGRAM ANH MAU
    // =====================================================

    // OpenCV luu anh theo thu tu BGR
    private static int[][] calculateColorHistogram(Mat image) {

        int[][] hist = new int[3][256];

        for (int y = 0; y < image.rows(); y++) {

            for (int x = 0; x < image.cols(); x++) {

                double[] pixel = image.get(y, x);

                int b = clamp((int) pixel[0]);
                int g = clamp((int) pixel[1]);
                int r = clamp((int) pixel[2]);

                hist[0][b]++;
                hist[1][g]++;
                hist[2][r]++;
            }
        }

        return hist;
    }

    // =====================================================
    // CAU 3: CHUYEN ANH MAU SANG ANH XAM
    // =====================================================

    // Gray = (R + G + B) / 3
    private static Mat convertToGrayByAverage(Mat image) {

        Mat gray = new Mat(
                image.rows(),
                image.cols(),
                CvType.CV_8UC1
        );

        for (int y = 0; y < image.rows(); y++) {

            for (int x = 0; x < image.cols(); x++) {

                double[] pixel = image.get(y, x);

                int b = (int) pixel[0];
                int g = (int) pixel[1];
                int r = (int) pixel[2];

                int value = (r + g + b) / 3;

                gray.put(y, x, value);
            }
        }

        return gray;
    }

    // =====================================================
    // CAU 4: TINH HISTOGRAM ANH XAM
    // =====================================================

    private static int[] calculateGrayHistogram(Mat gray) {

        int[] hist = new int[256];

        for (int y = 0; y < gray.rows(); y++) {

            for (int x = 0; x < gray.cols(); x++) {

                int value = clamp(
                        (int) gray.get(y, x)[0]
                );

                hist[value]++;
            }
        }

        return hist;
    }

    // =====================================================
    // TAO BANG TRA LUT DE CAN BANG HISTOGRAM
    // =====================================================

    private static int[] createEqualizationLut(
            int[] hist, int totalPixels) {

        int[] lut = new int[256];

        int cdf = 0;
        int cdfMin = 0;

        boolean foundFirst = false;

        for (int i = 0; i < 256; i++) {

            cdf += hist[i];

            if (!foundFirst && hist[i] > 0) {

                cdfMin = cdf;
                foundFirst = true;
            }

            if (totalPixels == cdfMin) {

                lut[i] = i;

            } else {

                double mapped =
                        (double) (cdf - cdfMin) * 255.0
                        / (totalPixels - cdfMin);

                lut[i] = clamp((int) Math.round(mapped));
            }
        }

        return lut;
    }

    // =====================================================
    // CAU 5: CAN BANG HISTOGRAM ANH XAM
    // =====================================================

    private static Mat equalizeGray(Mat gray) {

        int[] hist = calculateGrayHistogram(gray);

        int total = gray.rows() * gray.cols();

        int[] lut = createEqualizationLut(hist, total);

        Mat result = new Mat(
                gray.rows(),
                gray.cols(),
                CvType.CV_8UC1
        );

        for (int y = 0; y < gray.rows(); y++) {

            for (int x = 0; x < gray.cols(); x++) {

                int oldValue = clamp(
                        (int) gray.get(y, x)[0]
                );

                result.put(y, x, lut[oldValue]);
            }
        }

        return result;
    }

    // =====================================================
    // CAU 6A: CAN BANG ANH MAU TRONG KHONG GIAN RGB
    // =====================================================

    private static Mat equalizeRGB(Mat image) {

        int[][] hist = calculateColorHistogram(image);

        int total = image.rows() * image.cols();

        int[] lutB = createEqualizationLut(hist[0], total);
        int[] lutG = createEqualizationLut(hist[1], total);
        int[] lutR = createEqualizationLut(hist[2], total);

        Mat result = new Mat(
                image.rows(),
                image.cols(),
                CvType.CV_8UC3
        );

        for (int y = 0; y < image.rows(); y++) {

            for (int x = 0; x < image.cols(); x++) {

                double[] p = image.get(y, x);

                int b = lutB[clamp((int) p[0])];
                int g = lutG[clamp((int) p[1])];
                int r = lutR[clamp((int) p[2])];

                result.put(y, x, b, g, r);
            }
        }

        return result;
    }

    // =====================================================
    // CAU 6B: CAN BANG ANH MAU TRONG KHONG GIAN YCrCb
    // =====================================================

    private static Mat equalizeYCrCb(Mat image) {

        int rows = image.rows();
        int cols = image.cols();

        double[][] yChannel = new double[rows][cols];
        double[][] crChannel = new double[rows][cols];
        double[][] cbChannel = new double[rows][cols];

        int[] histY = new int[256];

        // B1: Chuyen BGR sang YCrCb
        for (int y = 0; y < rows; y++) {

            for (int x = 0; x < cols; x++) {

                double[] p = image.get(y, x);

                double b = p[0];
                double g = p[1];
                double r = p[2];

                double yy =
                        0.299 * r + 0.587 * g + 0.114 * b;

                double cb =
                        128.0 - 0.168736 * r
                        - 0.331264 * g + 0.5 * b;

                double cr =
                        128.0 + 0.5 * r
                        - 0.418688 * g - 0.081312 * b;

                int yValue = clamp(
                        (int) Math.round(yy)
                );

                yChannel[y][x] = yValue;
                cbChannel[y][x] = cb;
                crChannel[y][x] = cr;

                histY[yValue]++;
            }
        }

        // B2: Can bang histogram kenh Y
        int[] lutY = createEqualizationLut(
                histY, rows * cols
        );

        Mat result = new Mat(
                rows,
                cols,
                CvType.CV_8UC3
        );

        // B3: Chuyen nguoc YCrCb sang BGR
        for (int y = 0; y < rows; y++) {

            for (int x = 0; x < cols; x++) {

                int oldY = clamp(
                        (int) yChannel[y][x]
                );

                double newY = lutY[oldY];

                double cb = cbChannel[y][x] - 128.0;
                double cr = crChannel[y][x] - 128.0;

                double r = newY + 1.402 * cr;

                double g = newY
                        - 0.344136 * cb
                        - 0.714136 * cr;

                double b = newY + 1.772 * cb;

                result.put(
                        y,
                        x,
                        clamp((int) Math.round(b)),
                        clamp((int) Math.round(g)),
                        clamp((int) Math.round(r))
                );
            }
        }

        return result;
    }

    // =====================================================
    // VE HISTOGRAM ANH MAU
    // =====================================================

    private static Mat drawColorHistogram(int[][] hist) {

        Mat canvas = new Mat(
                HIST_HEIGHT,
                HIST_WIDTH,
                CvType.CV_8UC3,
                new Scalar(255, 255, 255)
        );

        drawAxes(canvas);

        int max = 1;

        for (int c = 0; c < 3; c++) {

            for (int i = 0; i < 256; i++) {

                if (hist[c][i] > max) {
                    max = hist[c][i];
                }
            }
        }

        double scaleX =
                (double) (HIST_WIDTH - 30) / 255.0;

        double scaleY =
                (double) (HIST_BOTTOM - HIST_TOP) / max;

        // Mau BGR: xanh duong, xanh la, do
        Scalar[] colors = {

                new Scalar(255, 0, 0),
                new Scalar(0, 180, 0),
                new Scalar(0, 0, 255)
        };

        for (int c = 0; c < 3; c++) {

            for (int i = 1; i < 256; i++) {

                int x1 = 15 + (int) Math.round(
                        (i - 1) * scaleX
                );

                int x2 = 15 + (int) Math.round(
                        i * scaleX
                );

                int y1 = HIST_BOTTOM - (int) Math.round(
                        hist[c][i - 1] * scaleY
                );

                int y2 = HIST_BOTTOM - (int) Math.round(
                        hist[c][i] * scaleY
                );

                drawLine(
                        canvas,
                        x1, y1,
                        x2, y2,
                        colors[c]
                );
            }
        }

        return canvas;
    }

    // =====================================================
    // VE HISTOGRAM ANH XAM
    // =====================================================

    private static Mat drawGrayHistogram(int[] hist) {

        Mat canvas = new Mat(
                HIST_HEIGHT,
                HIST_WIDTH,
                CvType.CV_8UC3,
                new Scalar(255, 255, 255)
        );

        drawAxes(canvas);

        int max = 1;

        for (int i = 0; i < 256; i++) {

            if (hist[i] > max) {
                max = hist[i];
            }
        }

        double scaleX =
                (double) (HIST_WIDTH - 30) / 255.0;

        double scaleY =
                (double) (HIST_BOTTOM - HIST_TOP) / max;

        Scalar black = new Scalar(0, 0, 0);

        for (int i = 1; i < 256; i++) {

            int x1 = 15 + (int) Math.round(
                    (i - 1) * scaleX
            );

            int x2 = 15 + (int) Math.round(
                    i * scaleX
            );

            int y1 = HIST_BOTTOM - (int) Math.round(
                    hist[i - 1] * scaleY
            );

            int y2 = HIST_BOTTOM - (int) Math.round(
                    hist[i] * scaleY
            );

            drawLine(
                    canvas,
                    x1, y1,
                    x2, y2,
                    black
            );
        }

        return canvas;
    }

    // =====================================================
    // VE TRUC TOA DO HISTOGRAM
    // =====================================================

    private static void drawAxes(Mat image) {

        Scalar black = new Scalar(0, 0, 0);

        drawLine(
                image,
                15, HIST_TOP,
                15, HIST_BOTTOM,
                black
        );

        drawLine(
                image,
                15, HIST_BOTTOM,
                HIST_WIDTH - 10, HIST_BOTTOM,
                black
        );
    }

    // =====================================================
    // THUAT TOAN BRESENHAM VE DUONG THANG
    // =====================================================

    
private static void drawLine(
        Mat image,
        int x1, int y1,
        int x2, int y2,
        Scalar color) {

    int dx = Math.abs(x2 - x1);
    int dy = Math.abs(y2 - y1);

    int sx = x1 < x2 ? 1 : -1;
    int sy = y1 < y2 ? 1 : -1;

    int error = dx - dy;

    while (true) {

        if (x1 >= 0 && x1 < image.cols()
                && y1 >= 0 && y1 < image.rows()) {

            // Chi ghi 3 kenh B, G, R
            image.put(
                    y1,
                    x1,
                    color.val[0],
                    color.val[1],
                    color.val[2]
            );
        }

        if (x1 == x2 && y1 == y2) {
            break;
        }

        int twiceError = 2 * error;

        if (twiceError > -dy) {
            error -= dy;
            x1 += sx;
        }

        if (twiceError < dx) {
            error += dx;
            y1 += sy;
        }
    }
}


    // =====================================================
    // GIOI HAN GIA TRI PIXEL TRONG KHOANG 0 - 255
    // =====================================================

    private static int clamp(int value) {

        if (value < 0) {
            return 0;
        }

        if (value > 255) {
            return 255;
        }

        return value;
    }
}
