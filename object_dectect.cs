using System;
using System.Collections.Generic;
using Emgu.CV;
using Emgu.CV.Structure;
using Emgu.CV.CvEnum;
using Emgu.CV.Util;
using System.Drawing;

class Program
{
    static List<(int X, int Y, double Angle)> ObjectDetect(string imagePath)
    {
        Mat image = CvInvoke.Imread(imagePath, ImreadModes.Color);
        if (image.IsEmpty)
        {
            throw new Exception("Không load được ảnh BMP!");
        }

        Mat gray = new Mat();
        CvInvoke.CvtColor(image, gray, ColorConversion.Bgr2Gray);

        Mat blur = new Mat();
        CvInvoke.GaussianBlur(gray, blur, new Size(5, 5), 0);

        Mat thresh = new Mat();
        CvInvoke.Threshold(blur, thresh, 60, 255, ThresholdType.Binary);

        VectorOfVectorOfPoint contours = new VectorOfVectorOfPoint();
        CvInvoke.FindContours(thresh, contours, null, RetrType.External, ChainApproxMethod.ChainApproxSimple);

        var outputData = new List<(int X, int Y, double Angle)>();

        for (int i = 0; i < contours.Size; i++)
        {
            using (var contour = contours[i])
            {
                double area = CvInvoke.ContourArea(contour);
                if (area < 1e5) continue;

                RotatedRect rect = CvInvoke.MinAreaRect(contour);

                float cx = rect.Center.X;
                float cy = rect.Center.Y;
                float w = rect.Size.Width;
                float h = rect.Size.Height;
                double angle = rect.Angle;

                if (w < h)
                {
                    angle += 90;
                }

                outputData.Add(((int)cx, (int)cy, angle));
            }
        }

        return outputData;
    }

    static void Main(string[] args)
    {
        string imagePath = "images/Image_20250819164054900.bmp";
        var result = ObjectDetect(imagePath);

        foreach (var obj in result)
        {
            Console.WriteLine($"X: {obj.X}, Y: {obj.Y}, Angle: {obj.Angle:F2}");
        }
    }
}
