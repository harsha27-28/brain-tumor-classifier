
    # Preview is deliberately displayed BEFORE model loading and analysis.
    st.markdown("#### 🖼️ Uploaded MRI Preview")
    st.image(img, caption=f"Selected image: {uploaded.name}",
             use_container_width=True)

    # Show the Analyze button immediately. Heavy models are loaded only
    # after the user clicks it, not merely by opening the MRI Scan page.
    analyze_clicked = st.button(
        "🔍 Analyze MRI",
        type="primary",
        use_container_width=True,
        key="analyze_mri",
    )

    if analyze_clicked:
        try:
            with st.spinner(
                "Loading AI models (first run may take longer) and analyzing MRI..."
            ):
                bundle, cnn = load_models()
                scaler = bundle["scaler"]
                mask = bundle["mask"]
                svm = bundle["svm"]
                classes = list(bundle["classes"])

                probabilities = classify_image(img, cnn, scaler, mask, svm)
                predicted_index = int(np.argmax(probabilities))
                heatmap = make_occlusion_heatmap(
                    img, cnn, scaler, mask, svm, predicted_index
                )

            st.session_state["pred"] = {
                "key": file_key,
                "k": predicted_index,
                "proba": probabilities,
                "heatmap": heatmap,
                "classes": classes,
                "selected_count": int(np.sum(mask)),
                "total_features": len(mask),
            }
            store_log(
                st.session_state.get("username", ""),
                "analysis",
                f"{LABELS.get(classes[predicted_index], classes[predicted_index])} "
                f"{probabilities[predicted_index] * 100:.1f}%",
            )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.info(
                "Check that the model bundle exists and that its scaler, feature "
                "mask, SVM and class labels match the MobileNetV2 features."
            )
            return

    pred = st.session_state.get("pred")
    if not pred or pred.get("key") != file_key or "classes" not in pred:
        st.info("Your MRI preview is ready. Click **Analyze MRI** to generate the result.")
        return

    k = pred["k"]
    proba = pred["proba"]
    classes = pred["classes"]
    ist = timezone(timedelta(hours=5, minutes=30))

    col_img, col_rep = st.columns([1, 1])
    with col_img:
        st.markdown("#### 🔥 AI Region-Importance Heatmap")
        st.image(
            pred["heatmap"],
            caption="Highlighted regions influenced the classifier's prediction "
                    "(not a tumor boundary or confirmed tumor location).",
            use_container_width=True,
        )
        st.caption(
            "Warm colours indicate image regions whose removal changed the "
            "predicted-class confidence. This is an approximate model explanation."
        )

    with col_rep:
        st.markdown("### 📋 Analysis Report")
        st.caption(
            f"File: {uploaded.name} | Generated: "
            f"{datetime.now(ist).strftime('%d %b %Y, %I:%M %p')} IST"
        )
        st.subheader(LABELS.get(classes[k], str(classes[k])))
        st.write(f"Confidence: **{proba[k] * 100:.2f}%**")

        st.markdown("**Class probabilities**")
        for class_name, probability in zip(classes, proba):
            st.write(f"{LABELS.get(class_name, str(class_name))} - {probability * 100:.1f}%")
            st.progress(float(probability))

        st.caption(
            f"ZOA selected {pred['selected_count']} of "
            f"{pred['total_features']} CNN features."
        )

    if classes[k] != "notumor":
        st.warning(
            "The classifier predicted a tumor category. The heatmap only shows "
            "regions influencing the model; it does not prove that a tumor is "
            "present there or measure its boundary. A radiologist must review "
            "the original MRI."
        )
    else:
        st.success(
            "The classifier predicted no tumor for this image. This result "
            "does not rule out disease; consult a qualified doctor if there "
            "are symptoms or concerns."
        )

    st.warning(
        "Research and educational use only. Not a substitute for professional "
        "medical diagnosis. The heatmap is an explainability aid, not a "
        "clinically validated tumor segmentation."
    )


# ---------------------------------------------------------------
set_background()
if "user" in st.session_state:
    if st.session_state.pop("show_welcome", False):
        welcome_screen(st.session_state["user"])   # shows ~3.5 s, then reruns
    else:
        app_shell()
else:
    auth_page()
