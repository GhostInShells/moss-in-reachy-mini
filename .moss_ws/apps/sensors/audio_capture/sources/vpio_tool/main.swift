// vpio_tool — macOS 系统级回声消除(VPIO)拾音小工具(议题5 定稿)。
//
// 唯一工作:开 AVAudioEngine voice-processing 输入(系统"会议模式" AEC),
// 把消完回声的干净 PCM 不停吐到 stdout。协议:
//   首行  JSON {"rate":N,"channels":1,"dtype":"s16le"}\n  —— 格式由系统决定,工具自报
//   之后  裸 PCM (int16 LE, mono, 交错)
// 日志走 stderr。父进程死 → 管道断 → 写失败退出(生命周期天然绑定)。
//
// 编译:swiftc -O main.swift -o vpio_tool(Python 侧 macos_vpio.py 自动做,带缓存)。
// AEC 生效前提:TTS 播到同一默认输出设备即可,零接线;戴耳机无回声可消,无碍。

import AVFoundation
import Foundation

func log(_ msg: String) {
    FileHandle.standardError.write(("[vpio_tool] " + msg + "\n").data(using: .utf8)!)
}

let engine = AVAudioEngine()
let input = engine.inputNode

do {
    // 必须在读取 outputFormat 之前开 VPIO —— 开启会改变 inputNode 的输出格式。
    try input.setVoiceProcessingEnabled(true)
} catch {
    log("setVoiceProcessingEnabled failed: \(error)")
    exit(2)
}

// VPIO 开启后 outputFormat 变为多声道 deinterleaved(实测 9ch Float32)。
// channel 0 是处理后的单声道人声信号,手动取第一路做 Float32→Int16。
let hwFormat = input.outputFormat(forBus: 0)
guard hwFormat.sampleRate > 0 else {
    log("input node reports zero sample rate — no input device? (mic permission?)")
    exit(3)
}
let rate = Int(hwFormat.sampleRate)
log("VPIO enabled: hwFormat=\(hwFormat)")

let stdout = FileHandle.standardOutput
stdout.write("{\"rate\":\(rate),\"channels\":1,\"dtype\":\"s16le\"}\n".data(using: .utf8)!)

input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
    guard let channelData = buffer.floatChannelData,
          buffer.frameLength > 0 else { return }
    // channel 0 = VPIO 处理后的干净单声道人声
    let src = channelData[0]
    let len = Int(buffer.frameLength)
    var samples = [Int16](repeating: 0, count: len)
    for i in 0..<len {
        let f = src[i] * 32767.0
        samples[i] = Int16(max(-32768, min(32767, f)))
    }
    let data = samples.withUnsafeBytes { Data($0) }
    do {
        try stdout.write(contentsOf: data)
    } catch {
        // 管道断 = 父进程退出,正常终点。
        log("stdout closed, exiting")
        exit(0)
    }
}

do {
    try engine.start()
} catch {
    log("engine start failed: \(error)")
    exit(5)
}
log("running: VPIO input at \(rate) Hz → int16 mono stdout")

dispatchMain()
