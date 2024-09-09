//
//  Fusion3DApp.swift
//  Fusion3D
//
//  Created by Aditya Dudeja on 09/09/24.
//

import SwiftUI

@main
struct Fusion3DApp: App {
    @StateObject var scene = SceneModel()
    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(scene)
//            VideoEditor()
        }
    }
}
