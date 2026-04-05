import streamlit as st
import numpy as np

st.title("🎬 Movie Recommendation System")

st.write("Click the button to generate recommendations")

# Sample matrix
st.subheader("Enter Ratings (0 if not rated)")

A = []
for i in range(4):
    row = st.text_input(f"User {i+1} ratings (comma separated)", "5,3,0,1")
    row = [float(x) for x in row.split(",")]
    A.append(row)

A = np.array(A)
if st.button("Run Recommendation"):

    st.subheader("Original Matrix")
    st.write(A)

    # Eigen
    eig_vals, eig_vecs = np.linalg.eig(A @ A.T)
    st.subheader("Eigenvalues")
    st.write(eig_vals)

    # SVD
    U, S, VT = np.linalg.svd(A)
    # Keep only top 2 features
    k = 2
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    VT_k = VT[:k, :]

    A_pred = U_k @ S_k @ VT_k

    st.subheader("Predicted Ratings")
    st.write(np.round(A_pred, 2))

    st.subheader("Recommendations")

    for i in range(len(A)):
        recs = []
        for j in range(len(A[i])):
            if A[i][j] == 0:
                recs.append(f"Movie {j+1} → {round(A_pred[i][j],2)}")

        st.write(f"User {i+1}: {', '.join(recs)}")