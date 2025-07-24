package com.surendramaran.yolov8_instancesegmentation.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

class CameraOverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
    var overlayBitmap: Bitmap? = null
    private val paint = Paint().apply {
        isAntiAlias = true
        isFilterBitmap = true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        overlayBitmap?.let { bitmap ->
            if (width > 0 && height > 0) {
                // Create transformation matrix to properly scale and position the overlay
                val matrix = Matrix()

                val scaleX = width.toFloat() / bitmap.width
                val scaleY = height.toFloat() / bitmap.height

                // Use uniform scaling to maintain aspect ratio
                val scale = minOf(scaleX, scaleY)

                // Center the overlay
                val scaledWidth = bitmap.width * scale
                val scaledHeight = bitmap.height * scale
                val dx = (width - scaledWidth) / 2f
                val dy = (height - scaledHeight) / 2f

                matrix.setScale(scale, scale)
                matrix.postTranslate(dx, dy)

                canvas.drawBitmap(bitmap, matrix, paint)
            }
        }
    }

    fun updateOverlay(bitmap: Bitmap?) {
        overlayBitmap = bitmap
        post { invalidate() } // Ensure invalidate is called on UI thread
    }

    fun clearOverlay() {
        overlayBitmap = null
        post { invalidate() }
    }
}