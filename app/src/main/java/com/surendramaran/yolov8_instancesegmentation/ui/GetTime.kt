package com.surendramaran.yolov8_instancesegmentation.ui

data class GetTime(
    val preProcessTime:Long,
    val inferenceTime:Long,
    val postProcessTime:Long,
)
