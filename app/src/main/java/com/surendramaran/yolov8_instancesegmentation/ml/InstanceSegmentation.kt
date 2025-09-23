package com.surendramaran.yolov8_instancesegmentation.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Bitmap.Config
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import com.surendramaran.yolov8_instancesegmentation.ml.ImageUtils.scaleMask
import com.surendramaran.yolov8_instancesegmentation.ml.ImageUtils.smooth
import com.surendramaran.yolov8_instancesegmentation.ml.ImageUtils.toMask
import com.surendramaran.yolov8_instancesegmentation.ml.MetaData.extractNamesFromLabelFile
import com.surendramaran.yolov8_instancesegmentation.ml.MetaData.extractNamesFromMetadata
import com.surendramaran.yolov8_instancesegmentation.ui.GetTime
import com.surendramaran.yolov8_instancesegmentation.utils.Utils
import com.surendramaran.yolov8_instancesegmentation.utils.Utils.clone
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.CastOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.lang.Float.min
import java.nio.ByteBuffer

class InstanceSegmentation(
    context: Context,
    modelPath: String,
    labelPath: String?,
    private val smoothnessKernel: Int = 50,
    private val message: (String) -> Unit
) {
    private lateinit var tempMask: Array<IntArray>
    private var interpreter: Interpreter
    private var labels = mutableListOf<String>()

    private var tensorWidth = 0
    private var tensorHeight = 0
    private var numChannel = 0
    private var numElements = 0
    private var xPoints = 0
    private var yPoints = 0
    private var masksNum = 0
    private lateinit var context: Context

    private val imageProcessor = ImageProcessor.Builder()
        .add(NormalizeOp(INPUT_MEAN, INPUT_STANDARD_DEVIATION))
        .add(CastOp(INPUT_IMAGE_TYPE))
        .build()

    init {
        val startTime = System.currentTimeMillis()

        /* Using GPU cause problems */

//        val compatList = CompatibilityList()
//        val options = Interpreter.Options().apply{
//            if(compatList.bestOptionsForThisDevice){
//                val delegateOptions = compatList.bestOptionsForThisDevice
//                this.addDelegate(GpuDelegate(delegateOptions))
//            } else {
//                this.setNumThreads(4)
//            }
//        }

        this.context = context
        val model = FileUtil.loadMappedFile(context, modelPath)
        val compatibilityList = CompatibilityList()
        val gpuOptions: GpuDelegateFactory.Options = compatibilityList.bestOptionsForThisDevice
        if (compatibilityList.isDelegateSupportedOnThisDevice) {
            interpreter = Interpreter(model, Interpreter.Options().addDelegate(GpuDelegate(gpuOptions)))
        } else {
            val options = Interpreter.Options()
            options.setNumThreads(4)
            interpreter = Interpreter(model, options)
        }

        labels.addAll(extractNamesFromMetadata(model))
        if (labels.isEmpty()) {
            if (labelPath == null) {
                message("Model not contains metadata, provide LABELS_PATH in Constants.kt")
                labels.addAll(MetaData.TEMP_CLASSES)
            } else {
                labels.addAll(extractNamesFromLabelFile(context, labelPath))
            }
        }

        val inputShape = interpreter.getInputTensor(0)?.shape()
        val outputShape0 = interpreter.getOutputTensor(0)?.shape()
        val outputShape1 = interpreter.getOutputTensor(1)?.shape()

        if (inputShape != null) {
            tensorWidth = inputShape[1]
            tensorHeight = inputShape[2]

            // If in case input shape is in format of [1, 3, ..., ...]
            if (inputShape[1] == 3) {
                tensorWidth = inputShape[2]
                tensorHeight = inputShape[3]
            }
        }

        if (outputShape0 != null) {
            numChannel = outputShape0[1]
            numElements = outputShape0[2]
        }

        if (outputShape1 != null) {
            if (outputShape1[1] == 32) {
                masksNum = outputShape1[1]
                xPoints = outputShape1[2]
                yPoints = outputShape1[3]
            } else {
                xPoints = outputShape1[1]
                yPoints = outputShape1[2]
                masksNum = outputShape1[3]
            }
        }
        val endTime = System.currentTimeMillis()
        Log.e("Init", "Time:" + (endTime - startTime))
    }

    fun close() {
        interpreter.close()
    }

    fun invoke(
        frame: Bitmap,
        smoothEdges: Boolean,
        onSuccess: (Success) -> Unit,
        onFailure: (String, GetTime) -> Unit
    ) {
        if (tensorWidth == 0 || tensorHeight == 0
            || numChannel == 0 || numElements == 0
            || xPoints == 0 || yPoints == 0 || masksNum == 0
        ) {
            onFailure(
                "Interpreter not initialized properly",
                GetTime(preProcessTime = 0, inferenceTime = 0, postProcessTime = 0)
            )
            return
        }
        Log.w("Model:", "Starting Pre-processing")

        var preProcessTime = System.currentTimeMillis()

        val imageBuffer = preProcess(frame)
        Log.d("Model:", "Image buffer obtained")
        Log.w("Model:", "PreProcessing Complete")

        Log.w("Model:", "Creating Output Tensor")

        val coordinatesBuffer = TensorBuffer.createFixedSize(
            intArrayOf(1, numChannel, numElements),
            OUTPUT_IMAGE_TYPE
        )
        Log.d("Model:", "Output Tensor 1 - Coordinates Buffer created")
        val maskProtoBuffer = TensorBuffer.createFixedSize(
            intArrayOf(1, xPoints, yPoints, masksNum),
            OUTPUT_IMAGE_TYPE
        )
        Log.d("Model:", "Output Tensor 2 - Mask Buffer created")

        val outputBuffer = mapOf<Int, Any>(
            0 to coordinatesBuffer.buffer.rewind(),
            1 to maskProtoBuffer.buffer.rewind()
        )
        Log.d("Model:", "Created Map of Output Tensor")

        preProcessTime = System.currentTimeMillis() - preProcessTime
        Log.e("Model:", "Time taken for pre processing:" + preProcessTime)

        Log.w("Model:", "Passing Input data and Output Map to Model")
        var interfaceTime = System.currentTimeMillis()
        Log.w("Model:", "Executing TFLITE Model")
        interpreter.runForMultipleInputsOutputs(imageBuffer, outputBuffer)
        Log.w("Model:", "Execution Complete")
        interfaceTime = System.currentTimeMillis() - interfaceTime
        Log.e("Model:", "Time taken for execution:" + interfaceTime)

        Log.w("Model:", "Starting Post-Processing")
        var postProcessTime = System.currentTimeMillis()

        val bestBoxes = bestBox(coordinatesBuffer.floatArray) ?: run {
            onFailure(
                "No object detected", GetTime(
                    preProcessTime = preProcessTime,
                    inferenceTime = interfaceTime,
                    postProcessTime = 0
                )
            )
            return
        }

        val maskProto = reshapeMaskOutput(maskProtoBuffer.floatArray)

        val segmentationResults = bestBoxes.map {
            SegmentationResult(
                box = it,
                mask = getFinalMask(frame.width, frame.height, it, maskProto, smoothEdges),
                points = getContourPoints(tempMask)
            )
        }

        postProcessTime = System.currentTimeMillis() - postProcessTime
        Log.w("Model:", "Post-Processing Complete")
        Log.e("Model:", "Time taken for post-processing:" + postProcessTime)

        onSuccess(
            Success(
                preProcessTime = preProcessTime,
                interfaceTime = interfaceTime,
                postProcessTime = postProcessTime,
                results = segmentationResults,
            )
        )
    }

    private fun getContourPoints(tempMask: Array<IntArray>): List<Point> {
        val list = findContourPoints(tempMask, tensorWidth, tensorHeight)
        Log.d("DouglasP cker", "Raw contour points: ${list.size}")

        // Step 2: Order points to form continuous boundary
        val orderedPoints = orderContourPoints(list)

        // Step 3: Close contour (important for polygon)
        val closedContour = closeContour(orderedPoints)

        Log.d("DouglasP cker", "Ordered contour points: ${closedContour.size}")

        // Step 4: Calculate optimal epsilon
        val epsilon = calculateOptimalEpsilon(closedContour, 0.02)

        Log.d("DouglasP cker", "Calculated epsilon: $epsilon")

        // Step 5: Apply Douglas-Peucker simplification
        val simplifiedPoints = douglasPeucker(closedContour, epsilon)
        return simplifiedPoints
    }

    private fun orderContourPoints(contourPoints: List<Point>): List<Point> {
        if (contourPoints.size < 3) return contourPoints

        // Find starting point (leftmost, then topmost)
        val startPoint = contourPoints.minWith(compareBy<Point> { it.x }.thenBy { it.y })

        // Order points by angle from start point (clockwise)
        val centroid = Point(
            contourPoints.sumOf { it.x } / contourPoints.size,
            contourPoints.sumOf { it.y } / contourPoints.size
        )

        return contourPoints.sortedBy { point ->
            Math.atan2(point.y - centroid.y, point.x - centroid.x)
        }
    }

    private fun closeContour(orderedPoints: List<Point>): List<Point> {
        return if (orderedPoints.isNotEmpty() && orderedPoints.first() != orderedPoints.last()) {
            orderedPoints + orderedPoints.first() // Add first point at end to close the loop
        } else {
            orderedPoints
        }
    }

    private fun getFinalMask(
        width: Int,
        height: Int,
        output0: Output0,
        output1: List<Array<FloatArray>>,
        smoothEdges: Boolean
    ): Array<IntArray> {
        val output1Copy = output1.clone()
        val relX1 = output0.x1 * xPoints
        val relY1 = output0.y1 * yPoints
        val relX2 = output0.x2 * xPoints
        val relY2 = output0.y2 * yPoints
        Log.w("OutputList:", "xPoints:" + xPoints)
        Log.w("OutputList:", "yPoints:" + yPoints)

        val zero: Array<FloatArray> = Array(yPoints) { FloatArray(xPoints) { 0F } }
        for ((index, proto) in output1Copy.withIndex()) {
            for (y in 0 until yPoints) {
                for (x in 0 until xPoints) {
                    proto[y][x] *= output0.maskWeight[index]
                    if (x + 1 > relX1 && x + 1 < relX2 && y + 1 > relY1 && y + 1 < relY2) {
                        zero[y][x] += proto[y][x]
                    }
                }
            }
        }
        Log.d("OutputList:", "s:" + zero.size.toString())

        var scaledMask = zero.toMask()
        Log.d("OutputList:", "after zero:" + zero.size.toString())
        if (smoothEdges) {
            val smoothHeight = ((height.toDouble() / width.toDouble()) * 640).toInt()
            val smooth = scaledMask.scaleMask(640, smoothHeight)
            scaledMask = smooth.smooth(smoothnessKernel)
        }
        var mask = scaledMask.scaleMask(width, height)
        val height = mask.size
        val width = mask[0].size
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)

        for (y in 0 until height) {
            for (x in 0 until width) {
                val maskValue = mask[y][x]
                val color = if (maskValue > 0) {
                    // If the mask value is > 0, set the pixel to the desired color
                    Color.RED
                } else {
                    // Otherwise, set it to fully transparent
                    Color.TRANSPARENT
                }
                bitmap.setPixel(x, y, color)
            }
        }
//        Utils.saveToDevice(context, bitmap, "Final Mask.png")
        tempMask = scaledMask.scaleMask(tensorWidth, tensorHeight)
        tempWidth = width
        tempHeight = height
        return tempMask
    }

    private fun calculateOptimalEpsilon(
        contourPoints: List<Point>,
        percentage: Double = 0.02
    ): Double {
        val perimeter = calculatePerimeter(contourPoints)
        return percentage * perimeter
    }

    private fun calculatePerimeter(points: List<Point>): Double {
        if (points.size < 2) return 0.0

        var perimeter = 0.0
        for (i in 0 until points.size - 1) {
            perimeter += distance(points[i], points[i + 1])
        }

        return perimeter
    }

    private var tempWidth: Int = 640
    private var tempHeight: Int = 480

    private fun douglasPeucker(points: List<Point>, epsilon: Double): List<Point> {
        if (points.size <= 3) return points

        val first = points.first()
        val last = points.last()
        var maxDistance = 0.0
        var maxIndex = 0

        // Find point with maximum perpendicular distance from line segment
        for (i in 1 until points.size - 1) {
            val distance = perpendicularDistance(points[i], first, last)
            if (distance > maxDistance) {
                maxDistance = distance
                maxIndex = i
            }
        }

        return if (maxDistance > epsilon) {
            // Recursively simplify both segments
            val leftSegment = douglasPeucker(points.subList(0, maxIndex + 1), epsilon)
            val rightSegment = douglasPeucker(points.subList(maxIndex, points.size), epsilon)

            // Combine segments (remove duplicate middle point)
            leftSegment.dropLast(1) + rightSegment
        } else {
            // Segment is simple enough - return endpoints
            listOf(first, last)
        }
    }

    private fun perpendicularDistance(point: Point, lineStart: Point, lineEnd: Point): Double {
        val dx = lineEnd.x - lineStart.x
        val dy = lineEnd.y - lineStart.y

        // Handle degenerate case (line is actually a point)
        if (dx == 0.0 && dy == 0.0) {
            return distance(point, lineStart)
        }

        // Calculate perpendicular distance using cross product formula
        val numerator =
            Math.abs(dy * point.x - dx * point.y + lineEnd.x * lineStart.y - lineEnd.y * lineStart.x)
        val denominator = Math.sqrt(dx * dx + dy * dy)

        return numerator / denominator
    }

    private fun distance(p1: Point, p2: Point): Double {
        val dx = p1.x - p2.x
        val dy = p1.y - p2.y
        return Math.sqrt(dx * dx + dy * dy)
    }

    private fun findContourPoints(mask: Array<IntArray>, width: Int, height: Int): List<Point> {
        val contourPoints = mutableListOf<Point>()

        for (y in 1 until height - 1) {
            for (x in 1 until width - 1) {
                if (mask[y][x] == 1) {
                    // Check if this is a boundary pixel (has at least one background neighbor)
                    val hasBackgroundNeighbor = listOf(
                        mask[y - 1][x],
                        mask[y + 1][x],
                        mask[y][x - 1],
                        mask[y][x + 1],     // 4-neighbors
                        mask[y - 1][x - 1],
                        mask[y - 1][x + 1],
                        mask[y + 1][x - 1],
                        mask[y + 1][x + 1] // diagonal neighbors
                    ).any { it == 0 }

                    if (hasBackgroundNeighbor) {
                        contourPoints.add(Point(x.toDouble(), y.toDouble()))
                    }
                }
            }
        }

        return contourPoints
    }

    private fun reshapeMaskOutput(floatArray: FloatArray): List<Array<FloatArray>> {
        val all = mutableListOf<Array<FloatArray>>()
        for (mask in 0 until masksNum) {
            val array = Array(xPoints) { FloatArray(xPoints) { 0F } }
            for (c in 0 until xPoints) {
                for (r in 0 until yPoints) {
                    array[r][c] = floatArray[masksNum * yPoints * r + masksNum * c + mask]
                }
            }
            all.add(array)
        }
        for (c in all) {
            Log.w("OutputBuffer:", "list:" + c.size)
        }
        return all
    }


    private fun bestBox(array: FloatArray): List<Output0>? {

        val output0List = mutableListOf<Output0>()

        for (c in 0 until numElements) {
            var maxConf = CONFIDENCE_THRESHOLD
            var maxIdx = -1
            var currentInd = 4
            var arrayIdx = c + numElements * currentInd

            while (currentInd < (numChannel - masksNum)) {
                if (array[arrayIdx] > maxConf) {
                    maxConf = array[arrayIdx]
                    maxIdx = currentInd - 4
                }
                currentInd++
                arrayIdx += numElements
            }

            if (maxConf > CONFIDENCE_THRESHOLD) {
                val clsName = labels[maxIdx]
                val cx = array[c] // 0
                val cy = array[c + numElements] // 1
                val w = array[c + numElements * 2]
                val h = array[c + numElements * 3]
                val x1 = cx - (w / 2F)
                val y1 = cy - (h / 2F)
                val x2 = cx + (w / 2F)
                val y2 = cy + (h / 2F)
                if (x1 < 0F || x1 > 1F) continue
                if (y1 < 0F || y1 > 1F) continue
                if (x2 < 0F || x2 > 1F) continue
                if (y2 < 0F || y2 > 1F) continue

                val maskWeight = mutableListOf<Float>()
                while (currentInd < numChannel) {
                    maskWeight.add(array[arrayIdx])
                    currentInd++
                    arrayIdx += numElements
                }

                output0List.add(
                    Output0(
                        x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                        cx = cx, cy = cy, w = w, h = h,
                        cnf = maxConf, cls = maxIdx, clsName = clsName,
                        maskWeight = maskWeight
                    )
                )
            }
        }
        Log.e("OutputList:", output0List.size.toString())

        if (output0List.isEmpty()) return null

        return applyNMS(output0List)
    }

    private fun applyNMS(output0List: List<Output0>): MutableList<Output0> {
        val sortedBoxes = output0List.sortedByDescending { it.cnf }.toMutableList()
        val selectedBoxes = mutableListOf<Output0>()

        while (sortedBoxes.isNotEmpty()) {
            val first = sortedBoxes.first()
            selectedBoxes.add(first)
            sortedBoxes.remove(first)

            val iterator = sortedBoxes.iterator()
            while (iterator.hasNext()) {
                val nextBox = iterator.next()
                val iou = calculateIoU(first, nextBox)
                if (iou >= IOU_THRESHOLD) {
                    iterator.remove()
                }
            }
        }

        return selectedBoxes
    }

    private fun calculateIoU(box1: Output0, box2: Output0): Float {
        val x1 = maxOf(box1.x1, box2.x1)
        val y1 = maxOf(box1.y1, box2.y1)
        val x2 = minOf(box1.x2, box2.x2)
        val y2 = minOf(box1.y2, box2.y2)
        val intersectionArea = maxOf(0F, x2 - x1) * maxOf(0F, y2 - y1)
        val box1Area = box1.w * box1.h
        val box2Area = box2.w * box2.h
        return intersectionArea / (box1Area + box2Area - intersectionArea)
    }

    private fun preProcess(frame: Bitmap): Array<ByteBuffer> {
        Log.d("Model:", " bitmap before scaling:" + frame.height + "::" + frame.width)
        val resizedBitmap = addPaddingToBitmap(frame)
//        val resizedBitmap = Bitmap.createScaledBitmap(frame,tensorWidth,tensorHeight,false)
        Log.d(
            "Model:",
            " bitmap after scaling:" + resizedBitmap.height + "::" + resizedBitmap.width
        )
//        Utils.saveToDevice(context, resizedBitmap, "ResizedBitmap.png")
        val tensorImage = TensorImage(INPUT_IMAGE_TYPE)
        Log.e("Model:", "Tensor Image object created")
        tensorImage.load(resizedBitmap)
        Log.d("Model:", "Loaded input image into Tensor")
        val processedImage = imageProcessor.process(tensorImage)
        Log.d("Model:", "Processed Image obtained")
        return arrayOf(processedImage.buffer)
    }

    private fun addPaddingToBitmap(frame: Bitmap): Bitmap {
        val bitmap = Bitmap.createBitmap(tensorWidth, tensorHeight, frame.config)

        val canvas = Canvas(bitmap)
        canvas.drawColor(Color.GRAY)

        //Calculate the scaling factor for generic resizing
        val scaleFactor =
            min(tensorWidth.toFloat() / frame.width, tensorHeight.toFloat() / frame.height)

        val newWidth = frame.width * scaleFactor
        val newHeight = frame.height * scaleFactor

        val xOffset = (tensorWidth - newWidth) / 2
        val yOffset = (tensorHeight - newHeight) / 2

        val destRect = RectF(xOffset, yOffset, xOffset + newWidth, yOffset + newHeight)

        canvas.drawBitmap(frame, null, destRect, null)
        return bitmap
    }

    companion object {
        private const val INPUT_MEAN = 0f
        private const val INPUT_STANDARD_DEVIATION = 255f
        private val INPUT_IMAGE_TYPE = DataType.FLOAT32
        private val OUTPUT_IMAGE_TYPE = DataType.FLOAT32
        private const val CONFIDENCE_THRESHOLD = 0.5F
        private const val IOU_THRESHOLD = 0.5F
    }
}