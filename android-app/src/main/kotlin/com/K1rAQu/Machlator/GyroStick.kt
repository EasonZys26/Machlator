package com.K1rAQu.Machlator

import kotlin.math.abs

/**
 * Gyroscope aiming with a real controller (LiveSettings.gyroMode): its state goes on to [out] with the turn added to the
 * right stick, as the on-screen controller does it (ControlsEngine.gyro). "With marked buttons" means here: while the left
 * trigger is held, the aim button of nearly every game; the marks belong to the buttons on the screen.
 *
 * Without an Android class: the PC test (tests/test_controls) drives it.
 */
class GyroStick(
    private val out: PadOutput,
    /** The controller plays the game now, not the settings panel. */
    private val plays: () -> Boolean = { true },
) : PadOutput {
    companion object {
        private const val AIM_TRIGGER = 0.3f
        private const val NINTENDO = 0x057e

        /**
         * What a controller's gyroscope says, as the player sees it: turning to the right and tilting its far side up, in
         * the sensor's unit. A controller held in both hands has x to its right, y up and z towards the player, so there
         * is nothing to turn by the display's rotation. Nintendo's come through Android with other axes and three times
         * the speed (SDL found it so by trying).
         */
        fun turnOf(vendorId: Int, x: Float, y: Float, z: Float): Pair<Float, Float> =
            if (vendorId == NINTENDO) -z / 3f to -y / 3f else -y to x
    }

    var mode = ControlsEngine.GYRO_OFF
    var sens = 100
    var invertX = false
    var invertY = false

    private var buttons = 0
    private var lx = 0f
    private var ly = 0f
    private var rx = 0f
    private var ry = 0f
    private var lt = 0f
    private var rt = 0f
    private var gx = 0f
    private var gy = 0f

    private fun active(): Boolean =
        plays() && (mode == ControlsEngine.GYRO_ALWAYS || mode == ControlsEngine.GYRO_MARKED && lt >= AIM_TRIGGER)

    override fun state(buttons: Int, lx: Float, ly: Float, rx: Float, ry: Float, lt: Float, rt: Float) {
        this.buttons = buttons
        this.lx = lx
        this.ly = ly
        this.rx = rx
        this.ry = ry
        this.lt = lt
        this.rt = rt
        if (!active()) {
            gx = 0f
            gy = 0f
        }
        send()
    }

    /** The controller turns: to the right and with its far side up, in rad/s. Zeros when nobody listens any more. */
    fun turn(yawRight: Float, pitchUp: Float) {
        fun part(v: Float, invert: Boolean): Float {
            if (abs(v) < ControlsEngine.GYRO_NOISE) return 0f
            return (v * (if (invert) -1f else 1f) * sens / 100f / ControlsEngine.GYRO_FULL_RATE).coerceIn(-1f, 1f)
        }
        val on = active()
        val x = if (on) part(yawRight, invertX) else 0f
        val y = if (on) part(pitchUp, invertY) else 0f
        if (x == gx && y == gy) return
        gx = x
        gy = y
        send()
    }

    private fun send() = out.state(buttons, lx, ly, (rx + gx).coerceIn(-1f, 1f), (ry + gy).coerceIn(-1f, 1f), lt, rt)
}
